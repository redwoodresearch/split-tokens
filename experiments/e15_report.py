"""E15 report: tables, the figure and results/e15_rewire/SUMMARY.md, all from the result files.

    uv run experiments/e15_metrics.py && uv run experiments/e15_curves.py
    uv run experiments/e15_report.py            # tables.md + figures/e15_rewire.png + SUMMARY.md

Inputs: results/e15_rewire/cfgs/<run>.json (what was launched), runs/<run>/done.json and
eval_*.jsonl.gz (collected by e15_run.py), metrics.json, curves.json, interp/*.json, cost.json.
Prose comes from e15_summary_text.py; every number in it is filled in here.
"""

from __future__ import annotations

import json
from pathlib import Path

from e15_common import FIG, RES

REFS_Q36 = [  # reference numbers supplied by the lead (Qwen3.6-35B-A3B, 1,198 test conversations)
    ("untrained", 50.0),
    ("rank-32 LoRA, plain target, ~300 steps", 50.1),
    ("LoRA, auxiliary target + curriculum, 640 steps", 59.1),
    ("LoRA, canonicality pretraining (409,600 sequences) + mixed", 71.5),
]
REF_Q38 = ("Qwen3.8 LoRA, canonicality pretraining + mixed (E6)", 62.6)
D, R4 = 5120, 4  # hidden size, shared read directions per layer and part
N_NEURONS = 64 * 17408
TRAINABLE = 64 * (2 * R4 * D + 2 * 17408 * R4 + 17408)  # directions + coefficients + gate logits


def load() -> list[dict]:
    """Every launched configuration with whatever has been collected for it."""
    met = json.loads((RES / "metrics.json").read_text()) if (RES / "metrics.json").exists() else {}
    cur = json.loads((RES / "curves.json").read_text()) if (RES / "curves.json").exists() else {}
    out = []
    for p in sorted((RES / "cfgs").glob("*.json")):
        cfg = json.loads(p.read_text())
        d = RES / "runs" / cfg["name"]
        done = json.loads((d / "done.json").read_text()) if (d / "done.json").exists() else None
        out.append({"name": cfg["name"], "cfg": cfg, "done": done, "m": met.get(cfg["name"], {}), "curve": cur.get(cfg["name"], [])})  # fmt: skip
    return out


def describe(cfg: dict) -> dict:
    """Plain-language facts of a configuration, derived from the configuration itself."""
    pools = list(cfg["data"])
    task = "hash labels (control b)" if cfg["labels"] == "hash" else "positive control (characters)" if pools == ["char"] else "natural replay"  # fmt: skip
    recipe = "curriculum, 4 stages" if len(cfg["stages"]) == 4 else f"{len(cfg['stages'])} stage(s)"
    st = cfg["stages"][0]
    return {
        "task": task + (", SHUFFLED labels" if cfg["labels"] == "shuffled" else ""),
        "recipe": recipe,
        "n_pairs": sum(v["n"] for v in cfg["data"].values()),
        "steps": sum(s["steps"] for s in cfg["stages"]),
        "l0": cfg["l0"],
        "lr": cfg["lr"],
        "dense": st.get("dense_warmup", 0),
        "dense_lr": st.get("dense_lr"),
        "fixed": cfg.get("units") is not None,
        "rows": cfg.get("rows", False),
        "seed": cfg["seed"],
    }


def changed_params(done: dict, rows: bool = False) -> int:
    """Numbers that define the final change: per layer with a rewired neuron the 8 shared
    directions, plus 8 coefficients per rewired neuron (full rows: 2 x 5,120 per neuron)."""
    if rows:
        return done["n_units"] * 2 * D
    return len(done["by_layer"]) * 2 * R4 * D + done["n_units"] * 2 * R4


def cell(m: dict | None, key: str = "acc", ci: bool = True) -> str:
    if not m or m.get(key) is None or m[key][0] != m[key][0]:
        return "-"
    return f"{100 * m[key][0]:.1f} [{100 * m[key][1]:.1f}, {100 * m[key][2]:.1f}]" if ci else f"{100 * m[key][0]:.1f}"  # fmt: skip


def get(run: dict, ev: str, stratum: str = "all") -> dict | None:
    return (run["m"].get(ev) or {}).get(stratum)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print("wrote", path.relative_to(RES.parents[1]), len(text), "chars")


def sets_of(cfg: dict) -> tuple[str, str, str]:
    """(fit set, validation set, test set) of a configuration."""
    pools = list(cfg["data"])
    if pools == ["char"]:
        return "fit_char", "char_val", "syn_char_n1"
    return "fit_s4_full", "nat_val", "nat_div"


def phase(cfg: dict) -> str:
    kinds = {s.get("kind", "select") for s in cfg["stages"]}
    if cfg.get("units") is not None:
        return "fixed neurons" + (", full rows" if cfg.get("rows") else "")
    if kinds == {"dense"}:
        return "dense only"
    return "dense, then selection" if cfg.get("init") else "original recipe"


def table_all(runs: list[dict]) -> str:
    head = "| run | task | recipe | pairs | steps | penalty | neurons changed | layers | numbers defining the change | train fit % | validation % | test % | test within-pair % | test AUROC x100 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"  # fmt: skip
    rows = []
    for r in runs:
        cfg, done = r["cfg"], r["done"]
        if done is None:
            continue
        d = describe(cfg)
        fit, val, test = sets_of(cfg)
        ph = phase(cfg)
        dense_only = ph == "dense only"
        n_par = (
            TRAINABLE - 64 * 17408 if dense_only else changed_params(done, cfg.get("rows", False))
        )
        rows.append(
            f"| `{r['name']}` | {d['task']} | {ph} | {d['n_pairs']:,} | {d['steps']:,} | {'-' if dense_only or d['fixed'] else d['l0']:} | {done['n_units']:,} | {len(done['by_layer'])} | {n_par:,} | "
            f"{cell(get(r, fit), ci=False)} | {cell(get(r, val), ci=False)} | {cell(get(r, test))} | {cell(get(r, test), 'paired')} | {cell(get(r, test), 'auroc')} |"
        )
    return head + "\n" + "\n".join(rows)


STRATA = [
    ("all", "all"),
    ("more", "native side has MORE tokens"),
    ("equal", "same token count"),
    ("fewer", "native side has FEWER tokens"),
    ("trained_q", "trained wordings"),
    ("heldout_q", "held-out wordings"),
    ("seen_family", "task families seen in training"),
    ("heldout_family", "task families held out"),
]


def table_strata(run: dict, ev: str) -> str:
    """One row per stratum of an evaluation set of one run."""
    head = "| stratum | conversations / records | single-context accuracy % | within-pair % | AUROC x100 | says live: native side % | says live: replay side % |\n|---|---|---|---|---|---|---|"  # fmt: skip
    rows = []
    for key, label in STRATA:
        m = get(run, ev, key)
        if m:
            rows.append(f"| {label} | {m['n_items']} / {m['n_records']} | {cell(m)} | {cell(m, 'paired')} | {cell(m, 'auroc')} | {cell(m, 'say0_a', False)} | {cell(m, 'say0_b', False)} |")  # fmt: skip
    return head + "\n" + "\n".join(rows)


def table_sets(run: dict, evs: list[tuple[str, str]]) -> str:
    """One row per evaluation set of one run (generalisation table)."""
    head = "| evaluation set | pairs / records | single-context accuracy % | within-pair % | AUROC x100 | says live: first side % | says live: second side % |\n|---|---|---|---|---|---|---|"  # fmt: skip
    rows = []
    for ev, label in evs:
        m = get(run, ev)
        if m:
            rows.append(f"| {label} | {m['n_items']} / {m['n_records']} | {cell(m)} | {cell(m, 'paired')} | {cell(m, 'auroc')} | {cell(m, 'say0_a', False)} | {cell(m, 'say0_b', False)} |")  # fmt: skip
    return head + "\n" + "\n".join(rows)


def best_on_validation(runs: list[dict], pick) -> dict | None:
    """The run with the highest validation single-context accuracy among those `pick` accepts
    (ties: fewer neurons)."""
    cand = [r for r in runs if r["done"] and pick(r) and get(r, sets_of(r["cfg"])[1])]
    return max(cand, key=lambda r: (get(r, sets_of(r["cfg"])[1])["acc"][0], -r["done"]["n_units"]), default=None)  # fmt: skip


# ----------------------------------------------------------------------------- figure

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # palette slots 1-3 (validated all-pairs)
X0 = 0.45  # where "0 neurons" sits on the log axis


def _pt(run: dict, ev: str) -> tuple | None:
    m = get(run, ev)
    return None if not m else (100 * m["acc"][0], 100 * m["acc"][1], 100 * m["acc"][2])


def figure(runs: list[dict], base: dict, path: Path) -> None:
    """Left: test accuracy against the number of neurons whose read weights are changed.
    Right: test accuracy against the number of training pairs. One hue per task; marker shape
    separates the kinds of run; controls in grey."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = {r["name"]: r for r in runs if r["done"]}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.5, 6.2), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.55, 1]})  # fmt: skip
    series = [  # (task, colour, label, test set)
        ("cur", BLUE, "natural replay (native vs strict replay), 1,072 held-out conversations", "nat_div"),
        ("char", ORANGE, "positive control (one word as characters), 400 held-out pairs", "syn_char_n1"),
    ]  # fmt: skip

    def draw(a, x, p, color, marker, size=64, face=None, z=3):
        a.errorbar([x], [p[0]], yerr=[[p[0] - p[1]], [p[2] - p[0]]], fmt="none", ecolor=color, elinewidth=2, capsize=0, zorder=z - 1)  # fmt: skip
        a.scatter([x], [p[0]], s=size, color=face or color, marker=marker, edgecolor=color if face else SURFACE, linewidth=1.5, zorder=z)  # fmt: skip

    # ---- left: accuracy against neurons changed (training pairs fixed at 512)
    for task, color, _label, test in series:
        pts = []
        for name, r in by.items():
            c = r["cfg"]
            if not name.startswith(f"q38_{task}_n512_") or c["labels"] != "true" or c["seed"] != 0 or c.get("units") is not None:  # fmt: skip
                continue
            p = _pt(r, test)
            if p:
                pts.append((max(r["done"]["n_units"], X0), p, phase(c)))
        pts.sort()
        if pts:
            ax.plot([x for x, _, _ in pts], [p[0] for _, p, _ in pts], color=color, lw=2, zorder=2, solid_capstyle="round")  # fmt: skip
        for x, p, ph in pts:
            draw(ax, x, p, color, {"dense only": "s", "original recipe": "X"}.get(ph, "o"), 80 if ph == "dense only" else 64)  # fmt: skip
    for name, r in by.items():  # controls: grey, shape by kind
        c = r["cfg"]
        test = sets_of(c)[2]
        p = _pt(r, test)
        if not p or "_n512_" not in name:
            continue
        x = max(r["done"]["n_units"], X0)
        if c["labels"] == "shuffled" or c["labels"] == "hash":
            draw(ax, x, p, MUTED, "D" if c["labels"] == "shuffled" else "v", 52)
        elif c.get("units") is not None:
            draw(ax, x, p, MUTED, "P" if "rand" in name else "^", 60)
    bp = _pt(base, "nat_div")
    if bp:
        draw(ax, X0, bp, INK2, "o", 56, face=SURFACE)
    refs = [(50, "chance"), (100, "tokenizer check (ceiling)"), (REF_Q38[1], "LoRA on Qwen3.8, 241M parameters, canonicality pretraining + mixed (E6; canonicality wording)"), (REFS_Q36[3][1], "same recipe on Qwen3.6 (E6)"), (REFS_Q36[2][1], "Qwen3.6 LoRA, auxiliary target + curriculum (E2)")]  # fmt: skip
    for a in (ax, bx):
        a.set_facecolor(SURFACE)
        for y, _ in refs:
            a.axhline(y, color=MUTED if y in (50, 100) else GRID, lw=1, zorder=1)
        a.set_ylim(38, 104)
        a.set_yticks([40, 50, 60, 70, 80, 90, 100])
        a.tick_params(axis="both", length=0, labelcolor=INK2, labelsize=9)
        a.yaxis.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
    for y, text in refs:
        ax.text(1.6e6, y + 0.7, text, color=MUTED, fontsize=7.5, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(X0 / 1.6, 2.2e6)
    ticks = [X0, 1, 10, 100, 1_000, 10_000, 100_000, 1_114_112]
    ax.set_xticks(ticks, ["0\n(untrained)", "1", "10", "100", "1,000", "10,000", "100,000", "all\n1,114,112"])  # fmt: skip
    ax.minorticks_off()
    ax.set_xlabel("MLP neurons whose read weights are changed (512 training pairs)", color=INK, fontsize=10)  # fmt: skip
    ax.set_ylabel("single-context accuracy on held-out pairs, % (95% CI)", color=INK, fontsize=10)
    ax.set_title("Accuracy against the number of rewired neurons", color=INK, fontsize=12, loc="left", pad=12)  # fmt: skip

    # ---- right: accuracy against training pairs (penalty 6e-4, and the dense state)
    for task, color, _label, test in series:
        for ph, marker, ls in (("dense only", "s", (0, (1, 2))), ("dense, then selection", "o", "-")):  # fmt: skip
            pts = []
            for name, r in by.items():
                c = r["cfg"]
                if not name.startswith(f"q38_{task}_n") or c["labels"] != "true" or c["seed"] != 0 or phase(c) != ph or c.get("units") is not None:  # fmt: skip
                    continue
                if ph != "dense only" and abs(c["l0"] - 6e-4) > 1e-9:
                    continue
                p = _pt(r, test)
                if p:
                    pts.append((describe(c)["n_pairs"], p))
            pts.sort()
            if pts:
                bx.plot([x for x, _ in pts], [p[0] for _, p in pts], color=color, lw=2, ls=ls, zorder=2)  # fmt: skip
            for x, p in pts:
                draw(bx, x, p, color, marker, 64)
    bx.set_xscale("log", base=2)
    bx.set_xticks([8, 32, 128, 512, 2048], ["8", "32", "128", "512", "2,048"])
    bx.minorticks_off()
    bx.set_xlim(5, 3300)
    bx.set_xlabel("training pairs (same text, two tokenizations)", color=INK, fontsize=10)
    bx.set_title("Accuracy against the number of training pairs", color=INK, fontsize=12, loc="left", pad=12)  # fmt: skip
    from matplotlib.lines import Line2D

    h = lambda color, marker, label, **kw: Line2D([], [], color=color, marker=marker, lw=kw.pop("lw", 0), markersize=8, markeredgecolor=SURFACE, label=label, **kw)  # fmt: skip
    handles = [h(c, "o", lab, lw=2) for _, c, lab, _ in series]
    handles += [
        h(INK2, "o", "sparse: dense phase, then the original selection recipe (one point per penalty)"),
        h(INK2, "s", "dense phase only: every neuron's read weights changed (rank 4 per layer)"),
        h(INK2, "X", "original recipe unchanged (every gate closes before the cue is found)"),
        h(MUTED, "D", "control: labels shuffled per pair and side"),
        h(MUTED, "v", "control: labels = hash of the text"),
        h(MUTED, "P", "control: random neurons of the same number, trained from scratch"),
        h(MUTED, "^", "control: the selected neurons, retrained from scratch"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK, bbox_to_anchor=(0.5, -0.005), columnspacing=2.5, handletextpad=0.6)  # fmt: skip
    fig.suptitle("Sparse Rewiring on Qwen3.8-27B: can a few rewired MLP neurons tell live context from a replay of the same text?", color=INK, fontsize=13, x=0.012, ha="left", y=0.985)  # fmt: skip
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.30, wspace=0.12)
    fig.savefig(path, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    met_all = json.loads((RES / "metrics.json").read_text())
    figure(load(), {"m": met_all.get("base", {})}, FIG / "e15_rewire.png")
    for r in load():
        d = describe(r["cfg"])
        n = r["done"]["n_units"] if r["done"] else None
        print(r["name"], d["task"], d["recipe"], d["n_pairs"], "units", n, {k: cell(v.get("all"), ci=False) for k, v in r["m"].items()})  # fmt: skip
    print(FIG)
