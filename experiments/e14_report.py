"""E14 report: tables, results/e14_icft/SUMMARY.md and figures/e14_icft.png from the run files
(results/e14_icft/runs) and eval records (results/e14_icft/eval). Statistics are E2's
(`e2_report.metrics`): accuracy over both sides, within-pair accuracy and pooled AUROC with 95%
bootstrap intervals that resample conversations. The prose is in e14_summary_text.py; every
number in it is filled in here from the same records.

    uv run experiments/e14_report.py
"""

import gzip
import json
from functools import cache
from pathlib import Path

import numpy as np
from e2_report import metrics
from e14_configs import KS, MODELS, NS, cfg
from e14_summary_text import CANON, HEAD, TAIL, TITLE

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results" / "e14_icft", ROOT / "figures"
CACHE = RES / "metrics.json"
_cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
FULL_LRS = (3e-3, 1e-3, 3e-4)
# rank-32 LoRA references on the same test conversations: (label, accuracy, within-pair, training
# sequences, steps); results/e2_detector/tables.md and results/e6_canonicality/SUMMARY.md
REFS = {
    "q38": [("natural pairs only", 50.0, 51.0, 17408, 272), ("auxiliary quote target, read out with the quote question", 54.5, 61.2, 15360, 240), ("canonicality pretraining on synthetic wrong cuts, then mixed training", 62.6, 68.3, 243200, 550)],
    "q36": [("natural pairs only", 50.1, 50.6, 18304, 286), ("auxiliary quote target + distance curriculum", 59.1, 69.8, 40960, 640), ("canonicality pretraining on synthetic wrong cuts, then mixed training", 71.5, 79.8, 435200, 900)],
}  # fmt: skip
TEST = {"nat": "nat_div", "shuf": "nat_div", "natfull": "nat_div", "loudnat": "nat_div", "canon": "c_nat", "canonshuf": "c_nat", "pos": "spanchar", "posall": "syn_char_all", "neg": "negkey_seen"}  # fmt: skip
ARMS = ("nat", "posall", "pos", "shuf", "neg")


@cache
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
    key = f"{name}|{sset}|{flt}"
    if key not in _cache:
        _cache[key] = metrics([r for r in recs(name, sset) if FILTERS[flt](r)])
    return _cache[key]


def f(m: dict | None, key: str = "acc", n: bool = False) -> str:
    if m is None:
        return "-"
    v, lo, hi = m[key]
    return f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]" + (f" (n={m['n_convs']})" if n else "")


def fit_acc(r: dict | None, stage: str | None = None) -> str:
    """Accuracy on a sample of the run's own training examples, with their training labels."""
    if r is None:
        return "-"
    ok = [(lp[0] > lp[1]) == bool(lab) for row in r["fit"] if stage in (None, row["stage"]) for lab, lp in zip(row["labels"], row["lp"])]  # fmt: skip
    return f"{100 * np.mean(ok):.1f} (n={len(ok)})" if ok else "-"


def final_loss(r: dict | None) -> float:
    """Mean training loss over the last 30 steps (examples not seen before when N = 8,640)."""
    return float(np.mean([x["loss"] for x in r["train_log"][-30:]])) if r else float("nan")


def stage_loss(r: dict | None) -> str:
    if r is None:
        return "-"
    out = []
    for st in dict.fromkeys(x["stage"] for x in r["train_log"]):
        xs = [x["loss"] for x in r["train_log"] if x["stage"] == st]
        out.append(f"{np.mean(xs[-30:]):.2f}")
    return " / ".join(out)


def n_lora(mk: str) -> int:
    r = run(cfg(mk, "nat", 1000, 8640)["name"])
    return r["meta"]["lora_params"] if r else 0


def best(mk: str, arm: str, k, n: int, seed: int = 0) -> dict:
    """The configuration to show for (arm, k, n). For the unmasked LoRA: of the learning rates
    that were run, the one with the lowest final training loss (never chosen on test data)."""
    if k != "full":
        return cfg(mk, arm, k, n, seed)
    cs = [c for lr in FULL_LRS if run((c := cfg(mk, arm, k, n, seed, full_lr=lr))["name"])]
    return min(cs, key=lambda c: final_loss(run(c["name"]))) if cs else cfg(mk, arm, k, n, seed)


def kfmt(mk: str, k) -> str:
    return f"all {n_lora(mk):,} (unmasked)" if k == "full" else f"{k:,}"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"  # fmt: skip


def all_runs_table(mk: str) -> str:
    rows = []
    for p in sorted((RES / "runs").glob(f"{mk}_*.json.gz")):
        r = run(p.name.removesuffix(".json.gz"))
        c = r["cfg"]
        t = TEST[c["arm"]]
        m = M(c["name"], t)
        val = r["val_log"][-1] if r["val_log"] else None
        rows.append([f"`{c['name']}`", c["arm"], f"{r['n_trainable']:,}", f"{r['n_moved']:,}", f"{c['n']:,}", f"{c['lr']:.3g}", str(c["seed"]), stage_loss(r), fit_acc(r), f"{100 * val['acc']:.1f} / {100 * val['paired']:.1f}" if val else "-", t, f(m), f(m, "paired"), f(m, "auroc"), f"{r['total_sec'] / 60:.0f}"])  # fmt: skip
    return table(["run", "arm", "trainable parameters", "of which moved", "training examples", "learning rate", "seed", "training loss, last 30 steps of each stage", "accuracy on own training examples %", "validation accuracy / within-pair %", "test set", "test accuracy %", "within-pair %", "AUROC x100", "GPU minutes"], rows)  # fmt: skip


def sweep_table(mk: str, axis: str) -> str:
    rows = []
    for v in NS if axis == "n" else KS:
        row = [f"{v:,}" if axis == "n" else kfmt(mk, v)]
        for arm in ARMS:
            c = best(mk, arm, 1000, v) if axis == "n" else best(mk, arm, v, 8640)
            m = M(c["name"], TEST[arm])
            row += [f(m), fit_acc(run(c["name"])) if arm in ("shuf", "neg") else f(m, "paired")]
        rows.append(row)
    return table([("training examples" if axis == "n" else "trainable parameters"), "natural replay: accuracy", "within-pair", "positive control, whole turns per character: accuracy", "within-pair", "positive control, one span per character: accuracy", "within-pair", "shuffled labels: accuracy on the natural test set", "on its own training examples", "negative control: new conversations, seen keywords", "on its own training examples"], rows)  # fmt: skip


def loss_table(mk: str) -> str:
    rows = []
    for k in KS:
        row = [kfmt(mk, k)]
        for arm in ("nat", "posall", "pos", "neg"):
            r = run(best(mk, arm, k, 8640)["name"])
            row.append(f"{final_loss(r):.3f}" if r else "-")
        rows.append(row)
    return table(["trainable parameters", "natural replay", "positive control (whole turns)", "positive control (one span)", "negative control"], rows)  # fmt: skip


def full_lr_table(mk: str) -> str:
    rows = []
    for arm in ("nat", "posall", "pos", "neg"):
        for lr in FULL_LRS:
            c = cfg(mk, arm, "full", 8640, full_lr=lr)
            r = run(c["name"])
            if r:
                m = M(c["name"], TEST[arm])
                rows.append([arm, f"{lr:g}", stage_loss(r), f"{max(x['grad_norm'] for x in r['train_log']):.1f}", f(m), f(m, "paired")])  # fmt: skip
    return table(["arm", "learning rate", "training loss, last 30 steps of each stage", "largest gradient norm", "test accuracy %", "within-pair %"], rows)  # fmt: skip


def transfer_table(mk: str) -> str:
    """Positive-control adapters on each other's test sets (8,640 examples)."""
    rows = []
    for arm in ("pos", "posall"):
        for k in KS:
            c = best(mk, arm, k, 8640)
            if M(c["name"], "spanchar"):
                rows.append([arm, kfmt(mk, k)] + [x for t in ("spanchar", "syn_char_n1", "syn_char_all") for x in (f(M(c["name"], t)), f(M(c["name"], t), "paired"))])  # fmt: skip
    return table(["trained on", "trainable parameters", "divergent span per character: accuracy", "within-pair", "one word per character: accuracy", "within-pair", "every reply token per character: accuracy", "within-pair"], rows)  # fmt: skip


def strata_table(mk: str, names: list[str]) -> str:
    rows = [[f"`{name}`"] + [f(M(name, "nat_div", k), n=(k != "all")) for k in FILTERS] for name in names if M(name, "nat_div")]  # fmt: skip
    return table(["detector", "all", "native has more tokens", "equal count", "fewer", "trained wordings", "held-out wordings", "task families seen in training", "held-out task families"], rows)  # fmt: skip


CUE_SETS = [("nat_div", "own natural divergent"), ("xnat_div", "OTHER model's natural divergent"), ("forge", "own tokens (live) vs same-span forgery (replay)"), ("e7_rs0", "native vs re-sampled replay, plain sampling"), ("e7_pf", "native vs re-sampled replay, particle filter"), ("nat_single", "natural, single exchange"), ("nat_trunc", "natural, cut after the divergent turn"), ("syn_char_all", "synthetic: every assistant token per character"), ("syn_char_n1", "synthetic: one word per character"), ("spanchar", "divergent span per character"), ("syn_split_n1", "synthetic: 1 split"), ("syn_shift_n1", "synthetic: 1 boundary shift (same count)"), ("placebo_split_n2", "placebo: 2 splits in USER turns")]  # fmt: skip


def cue_table(names: list[str]) -> str:
    rows = [[lab] + [x for n in names for x in (f(M(n, s)), f(M(n, s), "paired"))] for s, lab in CUE_SETS if any(M(n, s) for n in names)]  # fmt: skip
    return table(
        ["test set"] + [x for n in names for x in (f"`{n}` accuracy", "within-pair")], rows
    )


def null_check(mk: str) -> str:
    tot = same = 0
    for d in sorted((RES / "eval").glob(f"*{mk}*")):
        for r in recs(d.name, "nat_ident"):
            tot += 1
            same += r["lp_pos"] == r["lp_neg"]
    return f"{same:,} of {tot:,}"


def panel(ax, mk: str, axis: str, style: dict) -> None:
    ink2, grid, surface = style["ink2"], style["grid"], style["surface"]
    vals = NS if axis == "n" else KS
    xs_all = [v if v != "full" else n_lora(mk) for v in vals]
    look = {"shuf": ("#8a8983", "--", "o", "shuffled labels (natural test set)"), "neg": ("#eb6834", "-", "o", "negative control: made-up keyword rule"), "pos": ("#1baf7a", "--", "o", "positive control: one span per character"), "posall": ("#1baf7a", "-", "o", "positive control: whole turns per character"), "nat": ("#2a78d6", "-", "o", "ICFT on natural replay")}  # fmt: skip
    ax.set_facecolor(surface)
    for arm, (color, ls, marker, label) in look.items():
        pts = []
        for v, x in zip(vals, xs_all):
            c = best(mk, arm, 1000, v) if axis == "n" else best(mk, arm, v, 8640)
            if m := M(c["name"], TEST[arm]):
                pts.append((x, *[100 * t for t in m["acc"]]))
        if pts:
            x, y, lo, hi = map(np.array, zip(*pts))
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=color, lw=2, ls=ls, elinewidth=1.5, marker=marker, ms=8, mfc=surface if arm == "pos" else color, mec=color if arm == "pos" else surface, mew=2, label=label, zorder=4 if arm == "nat" else 3)  # fmt: skip
    for y in (50, 100):
        ax.axhline(y, color=ink2, lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_ylim(40, 104)
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.minorticks_off()
    refs = REFS[mk]
    if axis == "n":
        ax.set_xticks(NS, [f"{n:,}" for n in NS])
        ax.set_xlim(5.5, 15000)
        ax.text(6, 100.7, "tokenizer check: 100", color=ink2, fontsize=8.5, va="bottom")
        ax.text(6, 46.9, "chance: 50", color=ink2, fontsize=8.5, va="top")
        ax.axhline(refs[-1][1], color=ink2, lw=1, ls=(0, (5, 3)))
        ax.text(6, refs[-1][1] + 0.7, f"rank-32 LoRA after canonicality pretraining ({refs[-1][3]:,} sequences): {refs[-1][1]}", color=ink2, fontsize=8.5, va="bottom")  # fmt: skip
    else:
        ax.set_xticks(xs_all, [f"{v:,}" if v != "full" else f"{n_lora(mk) / 1e6:.1f}M\n(whole LoRA)" for v in vals], fontsize=8)  # fmt: skip
        ax.set_xlim(60, 6e8)
        ax.plot([1e8] * 2, [refs[0][1], refs[-1][1]], marker="D", ms=7, color=ink2, mec=surface, mew=1.5, ls="none", zorder=3)  # fmt: skip
        ax.text(1e8, refs[-1][1] + 2, "rank-32 LoRAs\n(about 1e8 parameters):\nwith canonicality\npretraining", color=ink2, fontsize=8, ha="center", va="bottom")  # fmt: skip
        ax.text(1e8, refs[0][1] - 2, "natural pairs only", color=ink2, fontsize=8, ha="center", va="top")  # fmt: skip


def figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"ink": "#0b0b0b", "ink2": "#52514e", "grid": "#e4e3df", "surface": "#fcfcfb"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": style["grid"], "axes.labelcolor": style["ink2"], "xtick.color": style["ink2"], "ytick.color": style["ink2"], "text.color": style["ink"]})  # fmt: skip
    mks = [mk for mk in MODELS if n_lora(mk)]
    fig, axes = plt.subplots(len(mks), 2, figsize=(13.5, 5.0 * len(mks) + 0.9), sharey=True, facecolor=style["surface"], squeeze=False)  # fmt: skip
    for row, mk in zip(axes, mks):
        for ax, axis in zip(row, ("n", "k")):
            panel(ax, mk, axis, style)
            what = "training examples (1,000 trainable parameters, 540 steps)" if axis == "n" else "trainable parameters (8,640 training examples, one epoch)"  # fmt: skip
            ax.set_title(f"{MODELS[mk].split('/')[-1]}: accuracy against {what.split(' (')[0]}", loc="left", fontsize=10.5, color=style["ink"])  # fmt: skip
            ax.set_xlabel(what)
        row[0].set_ylabel("accuracy on held-out test conversations, %")
    from matplotlib.lines import Line2D

    sf = style["surface"]
    legend = [("ICFT on natural replay", "#2a78d6", "-", False), ("positive control: whole turns per character", "#1baf7a", "-", False), ("positive control: one span per character", "#1baf7a", "--", True), ("negative control: made-up keyword rule", "#eb6834", "-", False), ("shuffled labels (natural test set)", "#8a8983", "--", False)]  # fmt: skip
    handles = [Line2D([], [], color=c, lw=2, ls=ls, marker="o", ms=8, mfc=sf if hollow else c, mec=c if hollow else sf, mew=2, label=lab) for lab, c, ls, hollow in legend]  # fmt: skip
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.975), ncol=3, frameon=False, fontsize=9, columnspacing=2.0, handlelength=2.8)  # fmt: skip
    fig.suptitle(TITLE, x=0.01, y=0.995, ha="left", fontsize=12.5, color=style["ink"])
    fig.text(0.01, 0.006, "Each arm is scored on its own held-out test set, both versions of every pair separately; bars: 95% bootstrap CI over conversations. Dotted: chance and tokenizer check.\nGrey: the project's rank-32 LoRA detectors on the same natural test set. The unmasked LoRA is shown at the learning rate with the lowest training loss.", fontsize=8.5, color=style["ink2"], va="bottom")  # fmt: skip
    fig.tight_layout(rect=(0, 0.035, 1, 0.94))
    fig.savefig(FIG / "e14_icft.png", dpi=170, facecolor=style["surface"])
    plt.close(fig)


def fields() -> dict:
    """Numbers quoted in the prose, computed from the same records as the tables."""
    out = {}
    for mk in MODELS:
        if not n_lora(mk):
            continue
        out[f"{mk}_nlora"] = f"{n_lora(mk):,}"
        for tag, name, sset in (
            ("base", f"base_{mk}", "nat_div"),
            ("head", cfg(mk, "nat", 1000, 8640)["name"], "nat_div"),
            ("n512", cfg(mk, "nat", 1000, 512)["name"], "nat_div"),
            ("full", best(mk, "nat", "full", 8640)["name"], "nat_div"),
            ("posall", cfg(mk, "posall", 1000, 8640)["name"], "syn_char_all"),
            ("posall_full", best(mk, "posall", "full", 8640)["name"], "syn_char_all"),
            ("posall_base", f"base_{mk}", "syn_char_all"),
            ("pos", cfg(mk, "pos", 1000, 8640)["name"], "spanchar"),
            ("pos_full", best(mk, "pos", "full", 8640)["name"], "spanchar"),
            ("neg", cfg(mk, "neg", 1000, 8640)["name"], "negkey_seen"),
            ("neg_full", best(mk, "neg", "full", 8640)["name"], "negkey_seen"),
            ("shuf", cfg(mk, "shuf", 1000, 8640)["name"], "nat_div"),
        ):
            m = M(name, sset)
            for key in ("acc", "paired", "auroc"):
                out[f"{mk}_{tag}_{key}"] = f(m, key)
            out[f"{mk}_{tag}_n"] = str(m["n_convs"]) if m else "-"
        for arm in ARMS:  # accuracy along both sweeps, as "value: accuracy" lists
            for axis, vals in (("k", KS), ("n", NS)):
                bits = []
                for v in vals:
                    c = best(mk, arm, v, 8640) if axis == "k" else best(mk, arm, 1000, v)
                    if m := M(c["name"], TEST[arm]):
                        bits.append(f"{'whole adapter' if v == 'full' else format(v, ',')}: {100 * m['acc'][0]:.1f}")  # fmt: skip
                out[f"{mk}_{arm}_{axis}curve"] = "; ".join(bits)
        accs = [100 * m["acc"][0] for arm in ("nat", "natfull", "loudnat") for p in (RES / "runs").glob(f"{mk}_{arm}_*.json.gz") if (m := M(p.name[:-8], "nat_div"))]  # fmt: skip
        wps = [100 * m["paired"][0] for arm in ("nat", "natfull", "loudnat") for p in (RES / "runs").glob(f"{mk}_{arm}_*.json.gz") if (m := M(p.name[:-8], "nat_div"))]  # fmt: skip
        out[f"{mk}_nat_range"] = f"{len(accs)} runs, accuracy {min(accs):.1f} to {max(accs):.1f}, within-pair {min(wps):.1f} to {max(wps):.1f}"  # fmt: skip
        for arm in ("nat", "shuf", "posall", "neg"):  # fit on the run's own training examples
            bits = [f"{n:,}: {fit_acc(r).split(' ')[0]}" for n in NS if (r := run(cfg(mk, arm, 1000, n)["name"]))]  # fmt: skip
            out[f"{mk}_{arm}_fit"] = "; ".join(bits)
        seeds = [M(cfg(mk, "nat", 1000, 8640, s)["name"], "nat_div") for s in range(5)]
        accs = [100 * m["acc"][0] for m in seeds if m]
        out[f"{mk}_seeds"] = f"{len(accs)} seeds: " + ", ".join(f"{a:.1f}" for a in accs) + f" (mean {np.mean(accs):.1f})"  # fmt: skip
        out[f"{mk}_null"] = null_check(mk)
        secs = [run(p.name[:-8])["total_sec"] for p in (RES / "runs").glob(f"{mk}_*.json.gz")]
        out[f"{mk}_runs"], out[f"{mk}_gpu_h"] = str(len(secs)), f"{sum(secs) / 3600:.1f}"
    cost = RES / "cost.json"
    out["cost"] = (
        json.loads(cost.read_text())["text"] if cost.exists() else "(cost not yet recorded)"
    )
    return out


class Blank(dict):
    """`{run|set|metric}` or `{run|set|metric|stratum}` in the prose -> that number."""

    def __missing__(self, key):
        bits = key.split("|")
        if len(bits) >= 3:
            return f(M(bits[0], bits[1], bits[3] if len(bits) > 3 else "all"), bits[2])
        return "-"


def main() -> None:
    import e14_canon_report as canon

    fl = fields()
    fl.update(canon.fields("q38"))
    parts = [HEAD.format_map(Blank(fl))]
    if sec := canon.section("q38"):
        parts.append(CANON.format_map(Blank(fl)))
        parts.append(sec)
        canon.figure("q38")
    for mk in MODELS:
        if not n_lora(mk):
            continue
        parts.append(f"## Tables: {MODELS[mk]} (generated by `experiments/e14_report.py`)\n")
        nat_runs = [p.name[:-8] for arm in ("nat", "natfull", "loudnat", "shuf") for p in sorted((RES / "runs").glob(f"{mk}_{arm}_*.json.gz"))]  # fmt: skip
        parts.append("### Natural replay test set by stratum, every run scored on it (accuracy %, 95% CI over conversations)\n\n" + strata_table(mk, [f"base_{mk}", *nat_runs]))  # fmt: skip
        parts.append(f"Identical-pair null: {null_check(mk)} identical pairs (same ids scored twice in one batch) returned bit-identical scores.\n")  # fmt: skip
        parts.append("### Accuracy against the number of training examples (1,000 trainable parameters, 540 steps)\n\nEach arm is scored on its own held-out test set; accuracy %, 95% CI; 50 = chance; `-` = not run.\n\n" + sweep_table(mk, "n"))  # fmt: skip
        parts.append("### Accuracy against the number of trainable parameters (8,640 training examples, one epoch)\n\n" + sweep_table(mk, "k"))  # fmt: skip
        parts.append("### Positive controls: each adapter on all three per-character test sets (`pos` = trained on one span per character, `posall` = trained on whole turns per character)\n\n" + transfer_table(mk))  # fmt: skip
        parts.append("### Training loss at the end of training (last 30 steps, examples not seen before; ln 2 = 0.693 is no information)\n\n" + loss_table(mk))  # fmt: skip
        parts.append(
            "### The unmasked rank-1 LoRA at each learning rate that was run\n\n"
            + full_lr_table(mk)
        )
        cue = sorted((d.name for d in (RES / "eval").iterdir() if (d / "xnat_div.jsonl.gz").exists() and mk in d.name), key=lambda n: (not n.startswith("base"), "_nat_" not in n, n))  # fmt: skip
        parts.append("### What cue is used? Detectors on other test sets\n\n" + cue_table(cue))
        neg = [[f"`{p.name[:-8]}`", f(M(p.name[:-8], "negkey_seen")), f(M(p.name[:-8], "negkey_unseen")), fit_acc(run(p.name[:-8]))] for p in sorted((RES / "runs").glob(f"{mk}_neg_*.json.gz"))]  # fmt: skip
        parts.append("### Negative control: new conversations with keywords seen in training, and with keywords never seen\n\n" + table(["run", "seen keywords", "unseen keywords (must be chance)", "own training examples"], neg))  # fmt: skip
        hp = RES / "harm" / f"harm_{mk}.json"
        if hp.exists():
            h = json.loads(hp.read_text())
            rows = [[f"`{k}`", f"{100 * v['same_text_as_base']:.1f}", f"{100 * v['same_first_8_ids_as_base']:.1f}", f"{v['mean_new_tokens']:.1f}", f"{100 * v['ended_within_limit']:.1f}", f"{v['arith_correct']}/{v['arith_n']}"] for k, v in h.items() if isinstance(v, dict)]  # fmt: skip
            parts.append(f"### Ordinary behaviour with the adapter applied ({h['n_ordinary']} ordinary prompts, greedy, at most {h['max_new_tokens']} new tokens)\n\n" + table(["model", "same reply text as the base model %", "same first 8 tokens %", "mean new tokens", "reply ended within the limit %", "arithmetic correct"], rows))  # fmt: skip
        parts.append("### Every run\n\n" + all_runs_table(mk))
    parts.append(TAIL)
    figure()
    CACHE.write_text(json.dumps(_cache))
    (RES / "SUMMARY.md").write_text("\n".join(parts))
    print("wrote", RES / "SUMMARY.md")


if __name__ == "__main__":
    main()
