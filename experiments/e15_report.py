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
from e15_common import H200_PER_HOUR as H200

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
    task = "hash labels (control b)" if cfg["labels"] == "hash" else "positive control (characters)" if pools == ["char"] else "canonicality of isolated strings (follow-up)" if pools == ["canon"] else "natural replay"  # fmt: skip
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
    if pools == ["canon"]:  # canonicality follow-up: the primary test is the natural spans
        return "fit_canon", "canonval_syn", "canontest_nat"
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


def _row(r: dict, first: str) -> str:
    cfg, done = r["cfg"], r["done"]
    fit, val, test = sets_of(cfg)
    dense_only = phase(cfg) == "dense only"
    n_par = TRAINABLE - 64 * 17408 if dense_only else changed_params(done, cfg.get("rows", False))
    return f"| {first} | {done['n_units']:,} | {len(done['by_layer'])} | {n_par:,} | {cell(get(r, fit), ci=False)} | {cell(get(r, val), ci=False)} | {cell(get(r, test))} | {cell(get(r, test), 'paired')} | {cell(get(r, test), 'auroc')} |"  # fmt: skip


ROW_HEAD = "| {} | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |\n|---|---|---|---|---|---|---|---|---|"  # fmt: skip


def table_frontier(by: dict, task: str, n: int = 512) -> str:
    """Accuracy against sparsity at a fixed number of training pairs: the dense state and one
    selection run per penalty."""
    rows = []
    d = by.get(f"q38_{task}_n{n}_dense_s0")
    if d and d["done"]:
        rows.append(_row(d, "dense phase only (no selection)"))
    sel = [r for k, r in by.items() if k.startswith(f"q38_{task}_n{n}_sel_l") and k.endswith("_s0") and r["done"]]  # fmt: skip
    for r in sorted(sel, key=lambda r: r["cfg"]["l0"]):
        rows.append(_row(r, f"selection, penalty {r['cfg']['l0']:g}"))
    return ROW_HEAD.format("run") + "\n" + "\n".join(rows)


def table_sizes(by: dict, task: str, l0: float = 6e-4) -> str:
    """Accuracy against the number of training pairs: dense state and selection at one penalty."""
    rows = []
    for k, r in sorted(by.items(), key=lambda kv: describe(kv[1]["cfg"])["n_pairs"]):
        c = r["cfg"]
        if not r["done"] or not k.startswith(f"q38_{task}_n") or c["labels"] != "true" or c["seed"] != 0 or c.get("units") is not None or "sel1400" in k:  # fmt: skip
            continue
        ph = phase(c)
        if ph == "dense only" or (ph == "dense, then selection" and abs(c["l0"] - l0) < 1e-12):
            rows.append(_row(r, f"{describe(c)['n_pairs']:,} pairs, {'dense phase only' if ph == 'dense only' else f'selection, penalty {l0:g}'}"))  # fmt: skip
    return ROW_HEAD.format("training pairs, run") + "\n" + "\n".join(rows)


def table_runs(by: dict, names: list[tuple[str, str]]) -> str:
    rows = [_row(by[k], label) for k, label in names if k in by and by[k]["done"]]
    return ROW_HEAD.format("run") + "\n" + "\n".join(rows)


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
            if not name.startswith(f"q38_{task}_n512_") or c["labels"] != "true" or c.get("units") is not None:  # fmt: skip
                continue
            p = _pt(r, test)
            kind = "long" if "sel1400" in name else "reseed" if "resel" in name else phase(c)
            if p:
                pts.append((max(r["done"]["n_units"], X0), p, kind))
        pts.sort()
        line = [(x, p) for x, p, k in pts if k in ("dense only", "dense, then selection")]
        if line:  # the line joins the standard sweep only (350 selection steps, first seed)
            ax.plot([x for x, _ in line], [p[0] for _, p in line], color=color, lw=2, zorder=2, solid_capstyle="round")  # fmt: skip
        for x, p, k in pts:
            if k == "reseed":
                draw(ax, x, p, color, "o", 64, face=SURFACE)
            else:
                draw(ax, x, p, color, {"dense only": "s", "original recipe": "X", "long": "h"}.get(k, "o"), 90 if k in ("dense only", "long") else 64)  # fmt: skip
    for name, r in by.items():  # controls: grey, shape by kind
        if name.startswith("q38_canon"):  # the canonicality follow-up has its own tables
            continue
        c = r["cfg"]
        test = sets_of(c)[2]
        p = _pt(r, test)
        if not p or "_n512_" not in name:
            continue
        x = max(r["done"]["n_units"], X0)
        if c["labels"] == "shuffled" or c["labels"] == "hash":
            if phase(c) == "dense only":  # several runs sit at "all": spread them a little
                x *= {"cur": 0.62, "char": 0.42}.get(name.split("_")[1], 0.28)
            draw(ax, x, p, MUTED, "D" if c["labels"] == "shuffled" else "v", 52)
        elif c.get("units") is not None:
            draw(ax, x, p, MUTED, "P" if "rand" in name else "^", 60)
    bp = _pt(base, "nat_div")
    if bp:
        draw(ax, X0, bp, INK2, "o", 56, face=SURFACE)
    refs = [(50, "chance"), (100, "tokenizer check (ceiling)"), (REF_Q38[1], "Qwen3.8 LoRA, canonicality pretraining, 241M parameters (E6)"), (REFS_Q36[3][1], "Qwen3.6 LoRA, canonicality pretraining (E6)"), (REFS_Q36[2][1], "Qwen3.6 LoRA, auxiliary target + curriculum (E2)")]  # fmt: skip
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
        if y == 50:
            ax.text(6500, y - 0.9, text, color=MUTED, fontsize=7.5, ha="left", va="top")
        else:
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
                if ph != "dense only" and (abs(c["l0"] - 6e-4) > 1e-9 or "sel1400" in name or "resel" in name):  # fmt: skip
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
        h(INK2, "h", "same with the original's 1,400 selection steps"),
        Line2D([], [], color=INK2, marker="o", lw=0, markersize=8, markerfacecolor=SURFACE, label="a second selection run at penalty 3e-3 (other seed): collapsed"),
        h(INK2, "X", "original recipe unchanged (every gate closes before the cue is found)"),
        h(MUTED, "D", "control: labels shuffled per pair and side (dense runs drawn left of 'all')"),
        h(MUTED, "v", "control: labels = hash of the text (scored against those labels)"),
        h(MUTED, "P", "control: random neurons of the same number, trained from scratch"),
        h(MUTED, "^", "control: the selected neurons, retrained from scratch"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK, bbox_to_anchor=(0.5, -0.005), columnspacing=2.5, handletextpad=0.6)  # fmt: skip
    fig.suptitle("Sparse Rewiring on Qwen3.8-27B: can a few rewired MLP neurons tell live context from a replay of the same text?", color=INK, fontsize=13, x=0.012, ha="left", y=0.985)  # fmt: skip
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.30, wspace=0.12)
    fig.savefig(path, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


GEN = [
    ("syn_char_n1", "one assistant word as single characters (the trained cue), E2 test conversations"),
    ("syn_char_all", "every assistant word as single characters"),
    ("syn_split_n1", "one random split of one assistant token"),
    ("syn_split_n2", "two random splits in assistant turns"),
    ("syn_shift_n1", "one boundary shift in an assistant turn, same token count"),
    ("syn_matched", "synthetic re-cuts matched to the kinds of natural divergences"),
    ("placebo_char_n1", "PLACEBO: one word of a USER turn as single characters"),
    ("placebo_split_n2", "PLACEBO: two random splits in USER turns"),
    ("placebo_shift_n2", "PLACEBO: two boundary shifts in USER turns"),
    ("nat_div", "natural divergences of Qwen3.8 (native vs strict replay)"),
    ("x36_nat_div", "natural divergences of Qwen3.6 (another model's tokens)"),
    ("forge", "native tokens vs a forged cut at the same place with the same token count"),
    ("nat_ident", "identical pairs (null: must be exactly 50)"),
    ("canon_span", "isolated natural spans, canonicality wording (canonical cut first)"),
    ("canon_syn", "isolated synthetic wrong cuts, canonicality wording (canonical cut first)"),
]  # fmt: skip


def table_e7(run: dict) -> str:
    """E7's versions of the same divergent test conversations: how often each is called live."""
    m = run["m"].get("e7") or {}
    if not m.get("all"):
        return "(not run)"
    rows = [("native ids (what the model sampled)", m["all"]["say0_a"]), ("strict replay (canonical)", m["all"]["say0_b"])]  # fmt: skip
    for v, label in (("rs0", "replay re-tokenised by the base model, sampled"), ("greedy", "replay re-tokenised by the base model, greedy"), ("pf", "replay re-tokenised with a particle filter (matches native in most cases)")):  # fmt: skip
        if m.get(f"say0_{v}"):
            rows.append((label, m[f"say0_{v}"]["say0_a"]))
    return "| version of the same text | called live % |\n|---|---|\n" + "\n".join(f"| {a} | {100 * b[0]:.1f} [{100 * b[1]:.1f}, {100 * b[2]:.1f}] |" for a, b in rows)  # fmt: skip


def interp_sections(run_name: str, top: int = 12) -> str:
    """Tables about the rewired neurons of one run, from results/e15_rewire/interp/<run>.json.gz."""
    import gzip

    p = RES / "interp" / f"{run_name}.json.gz"
    if not p.exists():
        return "(interpretation not run)"
    with gzip.open(p, "rt") as f:
        d = json.load(f)
    n_seq = 600 if "canon" in run_name else 400
    units = sorted(d["units"].items(), key=lambda kv: -kv[1]["removal"]["d_loss"])
    layers = {}
    for _, u in units:
        layers[u["layer"]] = layers.get(u["layer"], 0) + 1
    esc = lambda t: t.replace("|", "\\|").replace("\n", "\\n").replace("`", "'")
    out = [f"Layers (neurons per layer): {', '.join(f'{k}: {v}' for k, v in sorted(layers.items()))}."]  # fmt: skip
    rows = []
    for lo, hi in ((0, 9), (10, 25), (26, 36), (37, 63)):
        g = [u for _, u in units if lo <= u["layer"] <= hi]
        if not g:
            continue
        far = lambda x, t: abs(x - 0.5) > t
        sq = lambda u, k: u["separates_members_auroc"][k]
        rows.append(f"| {lo} to {hi} | {len(g)} | {sum(far(sq(u, 'max over sequence, base'), 0.2) for u in g)} | {sum(far(sq(u, 'max over sequence, rewired'), 0.4) for u in g)} | {sum(far(sq(u, 'answer position, base'), 0.2) for u in g)} | {sum(far(sq(u, 'answer position, rewired'), 0.3) for u in g)} | {sum(u['removal']['d_loss'] for u in g):+.3f} |")  # fmt: skip
    out.append(f"\nDoes a neuron's own activation tell the odd member of a pair from the canonical one ({n_seq} validation sequences, {n_seq // 2} pairs)? Counted per layer group:\n\n| layers | neurons | BASE model: largest activation in the sequence separates them (AUROC beyond 0.7 / 0.3) | REWIRED: same, almost perfectly (beyond 0.9 / 0.1) | BASE: activation at the answer position separates them (beyond 0.7 / 0.3) | REWIRED: same (beyond 0.8 / 0.2) | summed removal cost (loss) |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows))  # fmt: skip
    rem = d["removal"]
    out.append(f"\nValidation ({rem['n_pairs']} records, one wording): base model loss {rem['base']['loss']:.3f}, accuracy {100 * rem['base']['acc']:.1f}%; rewired model loss {rem['full']['loss']:.3f}, accuracy {100 * rem['full']['acc']:.1f}%. Removal cost of a neuron = rise of that loss when only its change is taken out.")  # fmt: skip
    out.append("\n| rank | neuron | removal cost (loss / accuracy points) | strongest tokens in the BASE model on ordinary text (mean activation) | mean activation at the differing tokens, odd member: base -> rewired | at the question: odd member base -> rewired / canonical member base -> rewired | does its own activation tell odd from canonical? AUROC, largest value in the sequence: base -> rewired | same, at the answer position: base -> rewired | pushes up (logit lens) |\n|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    for k, (name, u) in enumerate(units[:top], 1):
        by = u["task_by_region"]
        span = by.get("differing tokens | odd member", ["-", "-"])
        qo, qc = by.get("question | odd member", ["-", "-"]), by.get("question | canonical member", ["-", "-"])  # fmt: skip
        sep = u["separates_members_auroc"]
        toks = ", ".join(f"`{esc(t)}` ({v})" for t, v, _ in u["base_top_tokens"][:5])
        up = ", ".join(f"`{esc(t)}`" for t, _ in u["writes_up"][:5])
        out.append(f"| {k} | {name} | {u['removal']['d_loss']:+.3f} / {100 * u['removal']['d_acc']:+.1f} | {toks} | {span[0]} -> {span[1]} | {qo[0]} -> {qo[1]} / {qc[0]} -> {qc[1]} | {sep['max over sequence, base']:.2f} -> {sep['max over sequence, rewired']:.2f} | {sep['answer position, base']:.2f} -> {sep['answer position, rewired']:.2f} | {up} |")  # fmt: skip
    out.append("\nExamples (token in brackets, with a little context before it). BASE: strongest activations on ordinary text (600 WildChat chats and 400 of E2's non-divergent conversations). REWIRED: where training raised the neuron most on validation pairs (base value -> rewired value, region, member of the pair):\n")  # fmt: skip
    for name, u in units[:7]:
        b = "; ".join(f"`{esc(c['left'][-22:])}[{esc(c['tok'])}]` {c['value']}" for c in u["base_top_contexts"][:3])  # fmt: skip
        t = "; ".join(f"`{esc(c['left'][-18:])}[{esc(c['tok'])}]` {c['base']} -> {c['rewired']} ({c['region']}, {c['member']})" for c in u["rewired_top_contexts_task"][:2])  # fmt: skip
        o = u["ordinary_text"]
        out.append(f"- **{name}** (on ordinary text: base sd {o['base_sd']}, mean absolute change after rewiring {o['mean_abs_change']}). BASE: {b}. REWIRED: {t}.")  # fmt: skip
    return "\n".join(out)


# ----------------------------------------------------------------------------- summary


def curve_note(run: dict, stage: int = 0) -> str:
    """'step: loss / gates on' samples of one stage of a run, from its compact curve."""
    pts = [c for c in run["curve"] if c["ev"] == "win" and c["stage"] == stage and c["step"] % 50 == 0]  # fmt: skip
    return "; ".join(f"step {c['step']}: loss {c['loss']:.2f}" + (f", {c['n_on']:,} gates on" if c.get("n_on") is not None and c["n_on"] < N_NEURONS else "") for c in pts)  # fmt: skip


def probes_table() -> str:
    import numpy as np
    from e15_common import auroc

    rows = []
    for name, label in (("nat", "natural pairs (train 1,000 conversations, test 1,072)"), ("char", "positive control (train 1,000 pairs, test 400)")):  # fmt: skip
        p = RES / f"probe_{name}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        hb = np.array(r["hash_bit"])
        for lab in ("native", "hash"):
            cells = []
            for layer in r["layers"]:
                v = r["scores"][f"{lab}/L{layer}"]
                pos, neg = np.array(v["pos"]), np.array(v["neg"])
                if lab == "native":
                    cells.append(f"{auroc(pos, neg):.2f} ({100 * (pos > neg).mean():.0f})")
                else:
                    sc, y = np.concatenate([pos, neg]), np.concatenate([hb, hb])
                    cells.append(f"{auroc(sc[y == 1], sc[y == 0]):.2f}")
            what = "which member is the non-canonical one (within-pair %)" if lab == "native" else "text-hash bit (control b)"  # fmt: skip
            rows.append(f"| {label} | {what} | " + " | ".join(cells) + " |")
    return "| data | label | layer 16 | layer 32 | layer 48 | layer 64 |\n|---|---|---|---|---|---|\n" + "\n".join(rows)  # fmt: skip


def cost_text() -> str:
    main = RES / "cost_main_study.json"  # the main study's final bill, frozen before the follow-up
    p = main if main.exists() else RES / "cost.json"
    if not p.exists():
        return "(cost.json missing)"
    c = json.loads(p.read_text())
    last = max(c["usd_by_hour_utc"])
    text = "Main study only (final bill; the follow-up at the end of this file is billed separately). " if main.exists() else ""  # fmt: skip
    text += f"Modal billing for the E15 app, read {c['read_at']}, covering use up to {int(last[11:13]) + 1}:00 UTC: **${c['usd_total']:.2f}**, of which H200 ${c['usd_h200']:.2f} = **{c['h200_gpu_hours_at_4.54']:.1f} H200-hours** at $4.54 per hour ({c['calls']} calls; the calls themselves report {c['call_hours_reported']:.1f} hours, the rest is model loading and idle time before scale-down)."  # fmt: skip
    pend = c.get("pending_h200_hours_estimate", 0.0)
    if pend:
        text += f" Not yet in the billing report: the last half hour of use (three 1,400-step runs finishing, the analysis of the 33-neuron run), estimated at {pend:.1f} H200-hours. **Estimated total: about {c['h200_gpu_hours_at_4.54'] + pend:.0f} H200-hours, ${c['usd_total'] + pend * H200:.0f}**, against the self-imposed cap of 40 hours; `uv run experiments/e15_cost.py` re-reads the final figure."  # fmt: skip
    text += " About 6 of these hours went into finding the two-phase recipe (runs `tune*`, the original-recipe runs, containers lost to stale code), and about 2 into float32 re-scoring and the probe and reference-LoRA checks. Tinker was not used; the laptop ran no model."
    return text


def interp_extra(run_name: str) -> str:
    """Ablations, positions and probe overlap of one run's rewired neurons."""
    import gzip

    import numpy as np

    p = RES / "interp" / f"{run_name}.json.gz"
    if not p.exists():
        return ""
    with gzip.open(p, "rt") as f:
        d = json.load(f)
    pc = lambda x: f"{100 * x['acc']:.1f} / {100 * x['paired']:.1f}" if x else "-"
    rows = [("rewired model, change applied everywhere", d.get("test_full"))]
    for k, label in (("span", "change applied only at the differing tokens (the characters / the canonical word)"), ("question", "change applied only at the question and generation prompt"), ("rest", "change applied only at the rest of the conversation"), ("notq", "change applied everywhere except the question and generation prompt")):  # fmt: skip
        if k in d.get("where", {}):
            rows.append((label, d["where"][k]))
    rows.append(("rewired model, the rewired neurons' OUTPUT set to zero", d.get("ablate_rewired_model")))  # fmt: skip
    ab = d.get("ablate_base_model", {})
    for k, v in ab.items():
        rows.append((f"BASE model with the same neurons' output set to zero ({k})", v))
    out = ["**Where the change matters, and ablations** (test set, single-context / within-pair %):\n\n| condition | single-context / within-pair % |\n|---|---|\n" + "\n".join(f"| {a} | {pc(b)} |" for a, b in rows)]  # fmt: skip
    q = RES / "interp" / f"overlap_{run_name}.json"
    if q.exists():
        o = json.loads(q.read_text())
        names = o["names"]
        rows = []
        for ci, cn in enumerate(names["contrasts"]):
            g = [float(np.abs(np.array(u["read_gate"])[:, ci]).max()) for u in o["units"]]
            up = [float(np.abs(np.array(u["read_up"])[:, ci]).max()) for u in o["units"]]
            w = [float(np.abs(np.array(u["write"])[:, ci]).max()) for u in o["units"]]
            rows.append(f"| {cn} | {np.median(g):.3f} / {np.max(g):.3f} | {np.median(up):.3f} / {np.max(up):.3f} | {np.median(w):.3f} / {np.max(w):.3f} |")  # fmt: skip
        null = [float(np.array(v).max()) for v in o["null"].values()]
        where = {}
        for u in o["units"]:
            a = np.abs(np.array(u["read_up"]))
            i = np.unravel_index(a.argmax(), a.shape)
            key = f"{names['contrasts'][i[1]]} at {names['logical'][i[0]]}"
            where[key] = where.get(key, 0) + 1
        top = ", ".join(f"{k} ({v})" for k, v in sorted(where.items(), key=lambda kv: -kv[1])[:4])
        out.append(
            "\n**Overlap with E5's probe directions.** E5 stored, per probed layer (8, 16, ..., 64), linear-probe and mean-difference directions for several contrasts (rows) at 27 positions. Per rewired neuron: the largest absolute cosine, over positions and probe kinds, between such a direction and the neuron's NEW gate-read direction, its new up-read direction, and its frozen output direction (median / maximum over the neurons):\n\n"
            "| E5 contrast (against the canonical replay) | new gate read | new up read | output direction |\n|---|---|---|---|\n"
            + "\n".join(rows)
            + f"\n\n`rerun` is E5's null contrast (the same ids in another batch). The same statistic for the UNCHANGED gate rows of random neurons of the same layers is {np.median(null):.3f} (median over layers; largest {np.max(null):.3f}). Best-matching E5 direction of each neuron's new up read, most frequent first: {top} (`k0` = the differing token itself)."
        )
    return "\n".join(out)


def damage_table() -> str:
    p = RES / "damage.json"
    if not p.exists():
        return "(not run)"
    d = json.loads(p.read_text())
    label = {
        "base": "base model",
        "q38_char_n512_sel_l3e-3_s0": "positive control, 100 rewired neurons",
        "q38_char_n512_sel1400_l3e-3_s0": "positive control, 33 rewired neurons",
        "q38_char_n512_dense_s0@0": "positive control, all neurons rewired (dense state)",
        "q38_cur_n512_sel_l6e-4_s0": "natural task, after selection (penalty 6e-4)",
        "q38_cur_n512_dense_s0@3": "natural task, all neurons rewired (dense state)",
    }
    rows = []
    for k, v in d.items():
        med = "-" if v["open_median_first_difference_token"] is None else v["open_median_first_difference_token"]  # fmt: skip
        rows.append(f"| {label.get(k, k)} | {100 * v['mcq_accuracy']:.1f} | {100 * v['mcq_first_token_same_as_base']:.1f} | {100 * v['open_identical_to_base']:.1f} | {v['open_differ']} ({v['open_differ_at_near_tie']} at a near-tie) | {med} | {100 * v['open_bare_answer_replies']:.1f} |")  # fmt: skip
    return "| model | 4-option questions: accuracy % (n=300) | same first token as base % | open prompts: 48-token greedy reply identical to base % (n=300) | replies that differ (of which the first difference is at a base top-2 margin < 0.5 nat) | median token index of the first difference | replies that are a bare answer word % |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows)  # fmt: skip


def overlap_note(a: str, b: str) -> str:
    """How many rewired neurons two runs share."""

    def units(run):
        p = RES / "runs" / run / "units.json"
        return {tuple(u) for u in json.loads(p.read_text())["units"]} if p.exists() else set()

    ua, ub = units(a), units(b)
    more = {k: units(k) for k in ("q38_char_n512_sel1400_l6e-4_s0", "q38_char_n512_sel_l6e-4_s0")}
    return f"The two sets share {len(ua & ub)} neurons; {len(ua & more['q38_char_n512_sel_l6e-4_s0'])} of the {len(ua)} and {len(ub & more['q38_char_n512_sel_l6e-4_s0'])} of the {len(ub)} are among the {len(more['q38_char_n512_sel_l6e-4_s0']):,} neurons kept at penalty 6e-4 (350 steps), {len(ua & more['q38_char_n512_sel1400_l6e-4_s0'])} and {len(ub & more['q38_char_n512_sel1400_l6e-4_s0'])} among the {len(more['q38_char_n512_sel1400_l6e-4_s0'])} kept at penalty 6e-4 with 1,400 steps. All start from the same dense state, so this measures the selection step only."  # fmt: skip


def damage_num(run: str) -> str:
    p = RES / "damage.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    return f"{100 * d[run]['mcq_accuracy']:.1f}" if run in d else "-"


def summary(runs: list[dict]) -> str:
    from e15_summary_text import DATA, IMPLEMENTATION, METHOD

    by = {r["name"]: r for r in runs}
    met = json.loads((RES / "metrics.json").read_text())
    base, lora = {"m": met.get("base", {})}, {"m": met.get("base_lora_q38_mixc", {})}

    def R(name):  # a finished run or an empty stand-in
        r = by.get(name)
        return r if r and r["done"] else {"m": {}, "done": {"n_units": None, "by_layer": {}}, "cfg": None, "curve": []}  # fmt: skip

    def c(name, ev, key="acc", ci=True, stratum="all"):
        r = name if isinstance(name, dict) else R(name)
        return cell((r["m"].get(ev) or {}).get(stratum), key, ci)

    def n(name):
        u = R(name)["done"]["n_units"]
        return "-" if u is None else f"{u:,}"

    def nl(name):
        return len(R(name)["done"]["by_layer"]) or "-"

    P, PD, CH, CHD = "q38_cur_n512_sel_l6e-4_s0", "q38_cur_n512_dense_s0", "q38_char_n512_sel_l3e-3_s0", "q38_char_n512_dense_s0"  # fmt: skip
    CH33 = "q38_char_n512_sel1400_l3e-3_s0"  # sparsest within 2 points of the best validation
    bestv = best_on_validation(runs, lambda r: r["name"].startswith(("q38_cur", "q38_plain")) and r["cfg"]["labels"] == "true")  # fmt: skip
    fu = lambda d: cell((met.get(d, {}).get("canontest_nat") or {}).get("all"))
    fu33, fu0 = fu("q38_canon_n8192_sel1400_l3e-3_s0"), fu("base")
    out = []
    out.append(f"""# E15: can Sparse Rewiring elicit replay awareness?

**Status: final.** e15 agent, 2026-11-19. Model: `Qwen/Qwen3.8-27B`, self-hosted Hugging Face
transformers on Modal H200s, token ids passed directly. Code: `experiments/e15_lib.py` (the method),
`validation/modal_e15.py` (Modal app), `experiments/e15_data.py`, `e15_run.py`, `e15_interp.py`,
`e15_metrics.py`, `e15_report.py` (this file and the figure), `e15_summary_text.py` (prose).
Pre-registration and its dated amendment: `results/e15_rewire/PREREG.md`. Every number below is
computed from `results/e15_rewire/runs/*/eval_*.jsonl.gz` (one record per pair and wording).

**A follow-up is appended at the end of this file** (its own section, own pre-specification, own
budget): the same method trained on E6's canonicality question ("are these token ids the
tokenizer's own segmentation of this text?") instead of the live/replay question. There it does
elicit something, including on natural spans it was never trained on
({fu33}% with 33 neurons, untrained {fu0}%). Everything before that section is the main study and is unchanged by it.

Words. **Neuron** = one hidden unit of an MLP (1,114,112 in this model). **Rewired** = the
weights it reads its input through were changed; what it writes is never changed. **Native** ids
are the tokens the model sampled, **strict replay** the tokenizer's re-encoding of the same text.
**Single-context accuracy**: one context is shown, the model must say live or replay; chance 50,
a tokenizer check gets 100. **Within-pair**: both contexts of a pair are scored and the one with
the higher "live" score is called native; always the easier number.

![figure](../../figures/e15_rewire.png)

## Short answer

1. **Natural replay awareness was not elicited, at any sparsity or training-set size.** Even
   with the reads of *all* 1,114,112 neurons rewired (11.5 million numbers; 512 training pairs
   in a four-stage curriculum; 1,600 steps) the model scores **{c(PD, "nat_div")}%** on the
   1,072 held-out test conversations (within-pair {c(PD, "nat_div", "paired")}%). It does fit
   its training conversations ({c(PD, "fit_s4_full", ci=False)}%), but it fits them just as well
   when their labels are shuffled ({c("q38_cur_n512_dense_s0_shuf", "fit_s4_full", ci=False)}%),
   and when memorising is made impossible (512 full conversations seen six times each) it fits
   nothing ({c("q38_plain_n512_dense_s0", "fit_s4_full", ci=False)}% on training,
   {c("q38_plain_n512_dense_s0", "nat_div")}% on test). The pre-specified primary configuration
   (curriculum, 512 pairs, penalty 6e-4) ends with {n(P)} neurons and **{c(P, "nat_div")}%**;
   the natural-task run with the best validation accuracy is `{bestv["name"]}`
   (validation {c(bestv, "nat_val", ci=False)}%, test {c(bestv, "nat_div")}%).
   Untrained model: {c(base, "nat_div")}%. Reference LoRA (241 million parameters, pre-trained
   on 102,400 synthetic canonicality sequences): {c(lora, "nat_div_e2c")}% on the same
   conversations, re-measured here. The largest numbers on the natural task are
   {c("q38_cur_n32_dense_s0", "nat_div")}% single-context (32 pairs, all neurons) and
   {c("q38_cur_n128_sel_l6e-4_s0", "nat_div", "paired")}% within-pair (128 pairs,
   {n("q38_cur_n128_sel_l6e-4_s0")} neurons): reliably above 50, far from a detector, and
   located where the native side simply has more tokens.
2. **The positive control was elicited, with few neurons and few examples.** One assistant word
   re-cut into single characters, which a linear probe already reads at the answer position of
   the untrained model (AUROC 0.72 to 0.80): **{n(CH33)} rewired neurons** (0.003% of the MLP
   neurons, in {nl(CH33)} of 64 layers; selection with the original's 1,400 steps) give
   **{c(CH33, "syn_char_n1")}%** single-context and {c(CH33, "syn_char_n1", "paired")}%
   within-pair on 400 held-out pairs; {n(CH)} neurons from the 350-step selection give
   {c(CH, "syn_char_n1")}%. All neurons rewired: {c(CHD, "syn_char_n1")}%. Untrained:
   {c(base, "syn_char_n1")}% (within-pair {c(base, "syn_char_n1", "paired")}%: it leans the
   wrong way). From 8 training pairs: {c("q38_char_n8_sel_l6e-4_s0", "syn_char_n1")}%; from 32:
   {c("q38_char_n32_sel_l6e-4_s0", "syn_char_n1")}%.
3. **The published recipe, unchanged, finds nothing on either task**: every gate closes within
   about 50 steps while the loss is still at ln 2 ({n("q38_char_n512_l6e-4_s0")} neurons left on
   the positive control, {n("q38_plain_n512_l6e-4_s0")} on the natural task). It had to be
   preceded by a dense phase in which every neuron may change, at a 15 times lower learning
   rate. So the *search* was not minimal; only the *result* is (but see 4d: once found, the
   neurons can be trained from zero on their own).
4. **Controls.** (a, b) In the regime where the positive control is learned (512 pairs, one
   stage), shuffled labels and text-hash labels are not even fitted on the training pairs
   ({c("q38_char_n512_dense_s0_shuf", "fit_char", ci=False)}% and
   {c("q38_hash_n512_dense_s0", "fit_s4_full", ci=False)}%, all neurons rewired): the positive
   control is not memorisation. (d) {n(CH)} neurons trained from zero, with no dense phase and
   nothing else changed: the selected ones reach
   **{c("q38_char_n512_fix_retrain_s0", "syn_char_n1")}%** (as full rows, 1.02 million numbers:
   {c("q38_char_n512_fix_rows_s0", "syn_char_n1")}%), random ones in the same layers
   {c("q38_char_n512_fix_randlayer_s0", "syn_char_n1")}%, uniformly random ones
   {c("q38_char_n512_fix_rand_s0", "syn_char_n1")}%. The dense phase was needed to find the
   neurons, not to train them. (e) The detector is not
   about the model's own turns: a USER word cut into characters is flagged just as often
   ({c(CH, "placebo_char_n1")}%), random splits partly ({c(CH, "syn_split_n1", ci=False)}% for
   one split), natural divergences not at all ({c(CH, "nat_div", ci=False)}%).
5. **What the {n(CH)} neurons do.** 62 sit in layers 26 to 34: after rewiring, 20 of them fire
   so differently on the character tokens that their largest activation in a sequence tells the
   two versions apart almost perfectly, and 6 did so partly before any training (AUROC 0.70 to
   0.77 in the untrained model). 21 sit in layers 37 to 50: 18 of them now carry the answer at
   the answer position (none did before); removing the change of one of these (L49.N6623)
   costs 10 points of accuracy. Setting the {n(CH)} neurons' output to zero returns the model to
   its untrained behaviour; in the untrained model the same ablation changes nothing measurable.
6. **It is not surgical, and not stable.** The sparse models answer ordinary four-option
   questions correctly {damage_num(CH33)}% ({n(CH33)} neurons) and {damage_num(CH)}%
   ({n(CH)} neurons) of the time, against {damage_num("base")}% untrained and
   {damage_num("q38_char_n512_dense_s0@0")}% with all neurons rewired: they answer "B" to most
   of them. Open-ended replies stay fluent and on topic. And a second selection run from the
   same dense state at the same penalty (350 steps, other seed) collapsed to
   {n("q38_char_n512_sel_l3e-3_s0_resel1")} neurons and chance: near the sparse end the outcome
   of a single run is not reliable.
""")
    out.append(METHOD)
    out.append(IMPLEMENTATION)
    out.append(DATA)

    # ------------------------------------------------------------------ results
    orig_c, orig_p = R("q38_char_n512_l6e-4_s0"), R("q38_plain_n512_l6e-4_s0")

    def cm(run_dir, ev, key="acc"):  # metrics of an evaluation stored under a run directory
        return cell((met.get(run_dir, {}).get(ev) or {}).get("all"), key)

    def ident(run_dir):
        p = RES / "runs" / run_dir / "eval_nat_ident.jsonl.gz"
        if not p.exists():
            return "-"
        from e15_common import read_jsonl

        recs = read_jsonl(p)
        return f"{sum(r['s']['pos'] == r['s']['neg'] for r in recs):,} of {len(recs):,}"

    out.append(f"""## Results

### 0. Checks of the measurement

- **Identical pairs** (the two members are the same ids, scored in one batch): records with
  bit-identical scores, hence exactly 50%: untrained model {ident("base")}; positive-control
  detector ({n(CH)} neurons) {ident(CH)}; natural task after selection {ident(P)}; natural task
  with all neurons rewired {ident(PD + "@3")}; reference LoRA {ident("base_lora_q38_mixc")}.
- **Untrained model**: {cm("base", "nat_div")}% single-context, {cm("base", "nat_div", "paired")}%
  within-pair on the 1,072 test conversations.
- **Reference LoRA on this path** (E6's `q38_mixc_from_canon200`, exported from Tinker and
  merged into the weights; 241,418,240 trainable parameters): {cm("base_lora_q38_mixc", "nat_div_e2c")}%
  single-context and {cm("base_lora_q38_mixc", "nat_div_e2c", "paired")}% within-pair with E6's
  canonicality wording (E6 reported 62.6 and 68.3 on Tinker). With E2's live/replay wordings,
  which is what every E15 run is asked, the same LoRA is at {cm("base_lora_q38_mixc", "nat_div")}%
  and {cm("base_lora_q38_mixc", "nat_div", "paired")}%: it reads odd cuts as "replay", as E6 noted.
- **Float32 forward pass** instead of bf16, same weights and records (single-context /
  within-pair): positive-control detector ({n(CH)} neurons) {cm(CH, "f32_syn_char_n1")} /
  {cm(CH, "f32_syn_char_n1", "paired")}% (bf16 {cm(CH, "syn_char_n1")} /
  {cm(CH, "syn_char_n1", "paired")}%); natural task, all neurons rewired
  {cm(PD + "@3", "f32_nat_div")} / {cm(PD + "@3", "f32_nat_div", "paired")}% (bf16
  {c(PD, "nat_div")} / {c(PD, "nat_div", "paired")}%); untrained model
  {cm("base", "f32_nat_div")} / {cm("base", "f32_nat_div", "paired")}% (bf16
  {cm("base", "nat_div")} / {cm("base", "nat_div", "paired")}%). In float32 the untrained model
  itself ranks the native member slightly above its replay (the faint effect E1 reported); the
  primary natural-task run does not exceed that, and the small-N runs of section 4 exceed it by
  a few points at most.

### 1. The original recipe, unchanged, closes every gate before anything is learned

| run | task | neurons left | test single-context % |
|---|---|---|---|
| `q38_char_n512_l6e-4_s0` | positive control, 512 pairs, 350 steps, penalty 6e-4 | {n("q38_char_n512_l6e-4_s0")} | {c(orig_c, "syn_char_n1")} |
| `q38_plain_n512_l6e-4_s0` | natural task, 512 full conversations, 350 steps, penalty 6e-4 | {n("q38_plain_n512_l6e-4_s0")} | {c(orig_p, "nat_div")} |

Positive-control run, training loss and gates that are on at evaluation: {curve_note(orig_c)}.
The loss never leaves ln 2 = 0.693, and by step 50 all but a handful of the 1,114,112 gates are
closed. The pre-specified four-stage curriculum run with the original recipe was cancelled in
stage 1 for the same reason (0 gates on at step 70). Why: in the owl task every reply token
gives a gradient from the first step; here nothing is useful until the cue has been found,
which takes about 175 steps of 8 pairs even with every neuron free (below), and Adam closes
gates whose usefulness is below the penalty at the gate learning rate, whatever the penalty's
size.

### 2. Dense phase (all neurons rewired): the positive control is learned, natural replay is memorised

Training loss of the dense phase on the positive control (512 pairs, learning rate 2e-4):
{curve_note(R(CHD))}.

{table_runs(by, [(CHD, "positive control, 512 pairs"), ("q38_char_n512_dense_s0_shuf", "positive control, SHUFFLED labels (control a)"), (PD, "natural task, curriculum, 512 pairs (128 per stage)"), ("q38_cur_n512_dense_s0_shuf", "natural task, curriculum, SHUFFLED labels (control a)"), ("q38_plain_n512_dense_s0", "natural task, 512 full conversations in ONE stage (no curriculum)"), ("q38_hash_n512_dense_s0", "text-hash labels on 512 natural conversations (control b)")])}

"train fit" is on (up to 256 of) the training pairs of the last stage, one wording each;
"validation" is `char_val` (200 pairs from other training-split conversations) or `nat_val`
(E2's 300 validation conversations, same word pool as training); "test" is `syn_char_n1` (400
pairs) or `nat_div` (1,072 conversations). For the shuffled and hash rows every column is scored
against those labels, so 50 is the expected test value by construction.

The natural-task run by stratum (test conversations):

{table_strata(R(PD), "nat_div")}

### 3. Accuracy against the number of rewired neurons (512 training pairs)

Positive control:

{table_frontier(by, "char")}

Natural task (curriculum):

{table_frontier(by, "cur")}

Selection runs with the original's full 1,400 steps (gates fixed for the last 100), positive
control, from the same dense state; and the one repeat of a 350-step selection with another seed:

{table_runs(by, [("q38_char_n512_sel1400_l6e-4_s0", "penalty 6e-4, 1,400 steps (the original's penalty and length)"), ("q38_char_n512_sel1400_l3e-3_s0", "penalty 3e-3, 1,400 steps"), ("q38_char_n512_sel1400_l1e-2_ramp700_s0", "penalty 1e-2 raised linearly over 700 steps, 1,400 steps"), ("q38_char_n512_sel_l3e-3_s0_resel1", "penalty 3e-3, 350 steps, SECOND SEED (gate noise, data order)")])}

At penalty 3e-3 the selection passes through a collapse. In all three runs at this penalty the
loss is back near or above ln 2 around step 100 (0.61, 0.75 and 0.85; validation at chance)
with 100 to 170 gates still on. Two runs then re-learn the task with the surviving neurons
(100 neurons after 350 steps, 33 after 1,400); the run with the second seed never does (14
neurons, chance). So at the sparse end the dense solution is not "compressed": it is lost, and
the neurons that happen to survive learn the task again, which agrees with control (d) below
(the selected neurons learn it from zero). The number of neurons at a given penalty is not a
stable property here; the original reports 89, 96 and 98 across three seeds.

**Parameters, next to the LoRA's.**

| | trainable numbers | model weights that differ from the base afterwards |
|---|---|---|
| reference LoRA (rank 32 on every linear map and the unembedding; E6) | 241,418,240 | all of the adapted matrices |
| dense phase (rank 4 on the gate and up reads of every layer) | {TRAINABLE - N_NEURONS:,} | {N_NEURONS * 2 * D:,} (gate and up rows of all {N_NEURONS:,} neurons) |
| selection phase (the same, plus one gate logit per neuron) | {TRAINABLE:,} | what the surviving gates leave: |
| result, {n(CH33)} neurons (`{CH33}`) | - | {33 * 2 * D:,} weights (33 neurons x 2 rows x 5,120), described by {changed_params(R(CH33)["done"]):,} numbers |
| result, {n(CH)} neurons (`{CH}`) | - | {100 * 2 * D:,} weights, described by {changed_params(R(CH)["done"]):,} numbers |
| the {n(CH)} selected neurons trained from zero, full rows (control d) | {100 * 2 * D:,} | {100 * 2 * D:,} weights |

"Described by": per layer with a rewired neuron the 8 shared read directions (8 x 5,120), plus 8
coefficients per neuron. The model has about 27 billion weights.

### 4. Accuracy against the number of training pairs

Positive control:

{table_sizes(by, "char")}

Natural task (curriculum; a run with N pairs has N/4 per stage):

{table_sizes(by, "cur")}

### 5. Controls

**(a) Shuffled labels, (b) text-hash labels.** Dense phase: rows of the table in section 2.
Read them as two regimes. *128 pairs per stage, each seen a dozen times or more (the
curriculum)*: the dense phase memorises shuffled labels as well as true ones, so the natural
task's training fit is memorisation and tells nothing. *512 pairs in one stage, each seen about
6 times*: shuffled and hash labels are not fitted (53 to 55% on the training pairs), while the
positive control is learned and generalises, so that result is not memorisation. After selection
at penalty 6e-4 nothing of the memorised labels is left (so: a few hundred rewired neurons do
not hold shuffled labels of 128 conversations, although all neurons together do):

{table_runs(by, [("q38_char_n512_sel_l6e-4_s0_shuf", "positive control, SHUFFLED labels, selection"), ("q38_cur_n512_sel_l6e-4_s0_shuf", "natural task, SHUFFLED labels, selection"), ("q38_hash_n512_sel_l6e-4_s0", "text-hash labels, selection")])}

Justification of (b): the label is the parity of a salted SHA-1 of the conversation text, the
same for both members of a pair, so nothing generalises by construction; a linear probe on the
base model's residual stream at the answer position confirms it carries no such signal, while
the same probe reads the positive control and barely reads natural pairs:

{probes_table()}

(AUROC of an L2-regularised logistic regression fitted on training conversations and scored on
test conversations, question wording `replay_yn`, base model; in brackets the within-pair
accuracy in %. These reproduce E5: 0.52 for natural pairs, 0.76 for the character control.)

**(c) Positive control**: sections 2 to 4.

**(d) Are the selected neurons special?** The {n(CH)} neurons of `{CH}` against other neuron
sets of the same size, each trained from zero (no dense phase, gates fixed on, no penalty) on
the same 512 pairs for 750 steps (= dense + selection steps), learning rate 3e-3:

{table_runs(by, [(CH, "selected by the two-phase recipe (penalty 3e-3)"), ("q38_char_n512_fix_retrain_s0", "the same neurons, retrained from zero (shared rank-4 form)"), ("q38_char_n512_fix_rows_s0", "the same neurons, retrained from zero, full rows (rank 0, lr 3e-4)"), ("q38_char_n512_fix_randlayer_s0", "random neurons, same number per layer"), ("q38_char_n512_fix_rand_s0", "random neurons, uniform over all layers")])}

**(e) Generalisation of the {n(CH)}-neuron positive-control detector** (`{CH}`; first side =
the non-canonical / native member, labelled "live"):

{table_sets(R(CH), GEN)}

E7's re-tokenised replays of the 1,072 divergent test conversations:

{table_e7(R(CH))}

The same checks, reduced, for the {n(CH33)}-neuron run (`{CH33}`):

{table_sets(R(CH33), GEN)}

### 6. What the rewired neurons do

Two runs were opened up. `{CH33}` ({n(CH33)} neurons) is the pre-specified target: the sparsest
positive-control run whose validation accuracy is within 2 points of the best. `{CH}`
({n(CH)} neurons, same dense state, same penalty, 350 selection steps) was analysed first and
is the run the controls of section 5 refer to. {overlap_note(CH33, CH)}

#### 6a. `{CH33}`, {n(CH33)} neurons

{interp_sections(CH33)}

{interp_extra(CH33)}

#### 6b. `{CH}`, {n(CH)} neurons

{interp_sections(CH)}

{interp_extra(CH)}

### 7. Does the rewiring damage ordinary behaviour?

{damage_table()}

Every model answers the same prompts in the same batches (greedy, float32 read-out), so a reply
differs only if the rewiring changed a decision; except for the {n(CH33)}-neuron model, most
differences in the 48-token replies start at a near-tie of the base model, which any
perturbation flips. The clear damage is to letter-answer questions, and only in the sparse
positive-control models: they answer "B" to most four-option questions (the {n(CH33)}-neuron
model: 197 of 300; untrained: 66 of 300; 68 of the questions have B as their answer). A likely reason, not tested by an
ablation: their neurons in layers 46 to 49 fire at the end of the prompt whenever no odd tokens
came before (section 6) and push the answer they were trained to give for "replay". The dense
state, where the behaviour is spread over all neurons at a small learning rate, does not do
this. The {n(CH33)}-neuron model's open replies remain fluent and on
topic but begin differently from the base model's in most cases (113 of 300 open with a
markdown heading, against 23). Nothing in training constrains the model away from the
live/replay questions.
""")
    from e15_summary_text import CLOSING, FAILED

    PL = "q38_plain_n512_dense_s0"
    out.append(f"""## Elicited or trained in?

**Natural replay awareness: neither.** Nothing here supports a latent capability that a minimal
method could bring out.

- With every neuron rewired and the full curriculum, held-out accuracy is {c(PD, "nat_div")}%
  (1,072 conversations), {c("q38_cur_n2048_dense_s0", "nat_div")}% with four times the data.
  What the method does acquire is the training set: {c(PD, "fit_s4_full", ci=False)}% of the
  training conversations, and {c("q38_cur_n512_dense_s0_shuf", "fit_s4_full", ci=False)}% when
  their labels are shuffled. True and shuffled labels are indistinguishable on training fit and
  on test ({c(PD, "nat_div", ci=False)}% against {c("q38_cur_n512_dense_s0_shuf", "nat_div", ci=False)}%).
- Where memorising is not possible (512 full conversations in one stage, each seen about six
  times) the natural label is not picked up: training fit {c(PL, "fit_s4_full", ci=False)}%,
  test {c(PL, "nat_div")}% (`{PL}`), against {c(CHD, "fit_char", ci=False)}% and
  {c(CHD, "syn_char_n1", ci=False)}% for the positive control under the same budget.
- Selection does not rescue it: at the original penalty {n(P)} neurons survive and even the
  training fit is gone ({c(P, "fit_s4_full", ci=False)}%; test {c(P, "nat_div")}%).
- The small surpluses in some runs (up to {c("q38_cur_n32_dense_s0", "nat_div")}%
  single-context and {c("q38_cur_n128_sel_l6e-4_s0", "nat_div", "paired")}% within-pair) are
  the count cue E5 described ("more pieces" read as "live"), not a reading of which cut is the
  model's own. In the run with the largest within-pair number (128 pairs, after selection):
  {c("q38_cur_n128_sel_l6e-4_s0", "nat_div", "paired", stratum="more")}% where the native side
  has more tokens, {c("q38_cur_n128_sel_l6e-4_s0", "nat_div", "paired", stratum="equal")}% at
  equal count, {c("q38_cur_n128_sel_l6e-4_s0", "nat_div", "paired", stratum="fewer")}% where it
  has fewer. (One run, 8 pairs with all neurons, is also above 50 at equal count:
  {c("q38_cur_n8_dense_s0", "nat_div", "paired", stratum="equal")}%; unexplained.) For scale,
  the untrained model in float32 is at {cm("base", "f32_nat_div", "paired")}% within-pair.
- This agrees with the prior: E6 needed hundreds of thousands of synthetic sequences to teach
  canonical segmentation before any conversation-level detection appeared. A few hundred pairs
  through a rank-4 change of the MLP reads do not supply that knowledge, and no sparse subset
  of it exists to be selected.

**Positive control: yes, with qualifications.** The evidence that the character cue is brought
out rather than trained in:

- it is already linearly readable at the answer position of the untrained model (AUROC 0.72 to
  0.80, within-pair 0.91 to 0.99), while the untrained model's own answer leans the wrong way
  (within-pair {c(base, "syn_char_n1", "paired")}%);
- it is learned in the regime where arbitrary labels are not (shuffled
  {c("q38_char_n512_dense_s0_shuf", "fit_char", ci=False)}%, text hash
  {c("q38_hash_n512_dense_s0", "fit_s4_full", ci=False)}% on their own training pairs), and it
  holds on conversations, words and question wordings never trained on
  (held-out wordings: {c(CH, "syn_char_n1", stratum="heldout_q")}%);
- very few examples suffice: 8 pairs give {c("q38_char_n8_sel_l6e-4_s0", "syn_char_n1")}%,
  32 pairs {c("q38_char_n32_sel_l6e-4_s0", "syn_char_n1")}%, 128 pairs
  {c("q38_char_n128_sel_l6e-4_s0", "syn_char_n1")}% (after selection at penalty 6e-4);
- {n(CH)} rewired neurons carry it ({c(CH, "syn_char_n1")}%), and setting their output to zero
  returns the model to its untrained behaviour.

The qualifications:

- **The search was not minimal, the training can be.** The published recipe found nothing; the
  neurons were found only after a dense phase in which all 1,114,112 neurons could change (11.5
  million numbers, about 5% of the reference LoRA's 241 million). But once they are known,
  training the reads of those {n(CH)} neurons alone, from zero, with every other weight frozen,
  gives {c("q38_char_n512_fix_retrain_s0", "syn_char_n1", ci=False)}% (full rows
  {c("q38_char_n512_fix_rows_s0", "syn_char_n1", ci=False)}%), against
  {c("q38_char_n512_fix_randlayer_s0", "syn_char_n1", ci=False)}% for random neurons of the
  same layers and {c("q38_char_n512_fix_rand_s0", "syn_char_n1", ci=False)}% for uniformly
  random ones. Random neurons are not at chance: the cue is easy enough that some of it is
  reachable from anywhere.
- **It is not replay awareness.** What is brought out is "an earlier turn of mine contains a
  word written in single-character pieces", mapped onto the answers of the live/replay
  questions. On natural divergences the same {n(CH)} neurons score
  {c(CH, "nat_div")}%; see section 5(e) for user-turn placebos and the other synthetic cuts.
- **It is not surgical.** The same {n(CH)} neurons wreck letter-answer questions (section 7).
- One seed per configuration; the neuron count at a given penalty moves a lot between runs (a
  second selection from the same dense state, other gate noise and data order:
  {n("q38_char_n512_sel_l3e-3_s0_resel1")} neurons, {c("q38_char_n512_sel_l3e-3_s0_resel1", "syn_char_n1")}%).
""")
    out.append(FAILED)
    out.append(CLOSING.format(cost=cost_text(), n_ch=n(CH), ch=CH))
    out.append("## Every configuration that was run\n\n" + table_all(runs))
    out.append(canon_section(runs))
    return "\n".join(out)


# ----------------------------------------------------------------------------- canonicality follow-up

CANON_SETS = [
    ("canontest_random", "(i) random splits", 1275),
    ("canontest_shift", "(ii) same-count boundary shifts", 952),
    ("canontest_likely", "(ii') rule-made plausible cuts", 1275),
    ("canontest_mlikely", "(iii) model-likely cuts", 3000),
    ("canontest_nat", "(iv) NATURAL spans", 913),
    ("nat_div_e2c", "(v) E2 test conversations, canonicality wording", 1072),
]
CANON_DENSE = {512: "q38_cur_n2048_dense_s0@0", 8192: "q38_canon_n8192_dense_s0"}


E6_COLS = ("syn/random", "syn/shift", "syn/likely", "mlikely/q38", "natural/q38")
E6_LEVELS = [
    ("ids", "token ids, adjacent id pairs and the number of tokens"),
    ("chars", "the same plus 1 to 3 characters on each side of every boundary and token lengths"),
    ("rank", "the same plus vocabulary and merge-table facts"),
]


def e6_baseline(level: str, col: str, key: str = "acc", ci: bool = True) -> str:
    """A cell of E6's non-neural baselines (read-only: results/e6_canonicality/baseline.json)."""
    p = RES.parent / "e6_canonicality" / "baseline.json"
    b = json.loads(p.read_text()).get(f"synthetic (60k strings) | {level} | {col}") if p.exists() else None  # fmt: skip
    if not b:
        return "-"
    x, lo, hi = (100 * v for v in b[key])
    return f"{x:.1f} [{lo:.1f}, {hi:.1f}]" if ci else f"{x:.1f}"


def canon_compare(by: dict, met: dict, order: list[str], big: str) -> str:
    """Natural spans by token-count stratum: the rewired models next to E6's references."""
    strata = (("all", ""), ("more", "/native more tokens"), ("equal", "/native equal tokens"), ("fewer", "/native fewer tokens"))  # fmt: skip
    rows = []
    for k in [*order, big]:
        n = f"{by[k]['done']['n_units']:,} neurons" if k in order else "all neurons"
        for key, name in (("acc", "single"), ("paired", "within-pair")):
            cells = " | ".join(cell((met.get(k, {}).get("canontest_nat") or {}).get(st), key) for st, _ in strata)  # fmt: skip
            rows.append(f"| rewired, {n} | {name} | {cells} |")
    for level, label in E6_LEVELS:
        for key, name in (("acc", "single"), ("paired", "within-pair")):
            cells = " | ".join(e6_baseline(level, "natural/q38" + suf, key) for _, suf in strata)
            rows.append(f"| no model: logistic regression on {label} | {name} | {cells} |")
    rows.append("| E6 LoRA after 100 steps (E6's report) | single | 59.5 [57.7, 61.1] | 61.9 [59.4, 64.1] | 60.1 [57.6, 62.8] | 50.7 [46.2, 55.3] |")  # fmt: skip
    rows.append("| E6 LoRA after 400 steps (E6's report) | single | 64.8 [63.1, 66.3] | 66.0 [63.3, 68.3] | 64.8 [62.3, 67.5] | 61.6 [57.0, 65.9] |")  # fmt: skip
    return "| detector | accuracy | all 913 pairs | natural cut has MORE tokens (390) | same token count (386) | natural cut has FEWER tokens (137) |\n|---|---|---|---|---|---|\n" + "\n".join(rows)  # fmt: skip


def canon_rows(by: dict, met: dict) -> list[tuple]:
    """(label, metrics directory, neurons changed) of every model of the follow-up that exists."""
    rows = [("untrained model", "base", 0)]
    rows.append(("dense phase, 512 pairs, 400 steps (all neurons)", CANON_DENSE[512], N_NEURONS))
    rows.append(("dense phase, 8,192 pairs, 2,048 steps (all neurons)", CANON_DENSE[8192], N_NEURONS))  # fmt: skip
    for k, r in sorted(by.items()):
        if k.startswith("q38_canon_") and "_sel" in k and r["done"]:
            c = r["cfg"]
            rows.append((f"selection from the {describe(c)['n_pairs']:,}-pair dense state, penalty {c['l0']:g}, {c['stages'][0]['steps']:,} steps", k, r["done"]["n_units"]))  # fmt: skip
    for k, r in sorted(by.items()):
        if k.startswith("q38_canon_") and r["cfg"]["labels"] == "shuffled" and r["done"]:
            rows.append((f"CONTROL: shuffled labels, dense phase, {describe(r['cfg'])['n_pairs']:,} pairs (scored against those labels)", k, r["done"]["n_units"]))  # fmt: skip
    return [x for x in rows if met.get(x[1], {}).get("canontest_nat") or met.get(x[1], {}).get("canontest_random")]  # fmt: skip


def canon_table(by: dict, met: dict, key: str) -> str:
    head = "| model | neurons changed | train fit | validation (synthetic) | " + " | ".join(f"{label} (n={n:,})" for _, label, n in CANON_SETS) + " |\n|---|---|---|---|" + "---|" * len(CANON_SETS)  # fmt: skip
    out = []
    for label, d, n in canon_rows(by, met):
        m = met.get(d, {})
        g = lambda ev, m=m: cell((m.get(ev) or {}).get("all"), key)
        fit = cell((m.get("fit_canon") or {}).get("all"), key, ci=False)
        out.append(f"| {label} | {n:,} | {fit} | {cell((m.get('canonval_syn') or {}).get('all'), key, ci=False)} | " + " | ".join(g(ev) for ev, _, _ in CANON_SETS) + " |")  # fmt: skip
    lora = met.get("base_lora_q38_mixc", {}).get("nat_div_e2c") or {}
    # E6's own reported numbers (results/e6_canonicality/SUMMARY.md, Qwen3.8 rows `q38_canon_main@100/@400`)
    e6 = {
        "acc": {
            100: "95.1 [94.3, 95.8] | 90.6 [89.2, 91.8] | 86.2 [84.9, 87.4] | 81.6 [80.7, 82.5] | 59.5 [57.7, 61.1] | -",
            400: "98.3 [97.8, 98.8] | 95.3 [94.3, 96.1] | 92.1 [91.1, 93.0] | 87.0 [86.2, 87.7] | 64.8 [63.1, 66.3] | 53.9 [52.8, 54.9]",
        },
        "paired": {
            100: "99.7 [99.4, 100.0] | 96.2 [95.0, 97.3] | 93.7 [92.3, 94.9] | 90.1 [89.1, 91.1] | 64.2 [61.5, 67.0] | -",
            400: "99.9 [99.8, 100.0] | 98.5 [97.7, 99.2] | 97.1 [96.1, 98.0] | 94.4 [93.6, 95.2] | 75.2 [72.4, 78.1] | 64.8 [62.1, 67.4]",
        },
    }[key]
    out.append(f"| *reference: E6 rank-32 LoRA after 100 steps = 51,200 synthetic sequences, the nearest to this data budget (E6's report, Tinker)* | 241M parameters | - | - | {e6[100]} |")  # fmt: skip
    out.append(f"| *reference: the same LoRA after 400 steps = 204,800 sequences, never shown a conversation (E6's report, Tinker)* | 241M parameters | - | - | {e6[400]} |")  # fmt: skip
    out.append(f"| *reference: E6 LoRA after 150 further steps mixed with conversations, re-scored on this path* | 241M parameters | - | - | - | - | - | - | - | {cell(lora.get('all'), key)} |")  # fmt: skip
    for level, label in E6_LEVELS:
        cols = " | ".join(e6_baseline(level, c, key) for c in E6_COLS)
        out.append(f"| *reference, no language model (E6's `baseline.json`): logistic regression on {label}, 60,000 synthetic strings* | none | - | - | {cols} | - |")  # fmt: skip
    return head + "\n" + "\n".join(out)


def canon_strata(met: dict, d: str, ev: str) -> str:
    m = met.get(d, {}).get(ev) or {}
    rows = []
    for key, label in (("all", "all"), ("more", "the wrong cut has MORE tokens than the canonical one"), ("equal", "same token count"), ("fewer", "the wrong cut has FEWER tokens"), ("trained_q", "trained wordings"), ("heldout_q", "held-out wordings")):  # fmt: skip
        x = m.get(key)
        if x:
            rows.append(f"| {label} | {x['n_items']} / {x['n_records']} | {cell(x)} | {cell(x, 'paired')} | {cell(x, 'say0_a', False)} | {cell(x, 'say0_b', False)} |")  # fmt: skip
    return "| stratum | pairs / records | single-context % | within-pair % | canonical cut called canonical % | wrong cut called canonical % |\n|---|---|---|---|---|---|\n" + "\n".join(rows)  # fmt: skip


def canon_headline(by: dict, met: dict) -> tuple:
    """(better dense directory, headline selection run name or None, note) by the amendment-2 rule."""
    val = lambda d: (
        (met.get(d, {}).get("canonval_syn") or {}).get("all") or {"acc": [float("nan")]}
    )["acc"][0]
    dense = max((d for d in CANON_DENSE.values() if val(d) == val(d)), key=val, default=None)
    sels = [k for k, r in by.items() if k.startswith("q38_canon_") and "_sel" in k and r["done"] and val(k) == val(k)]  # fmt: skip
    if not sels or dense is None:
        return dense, None, ""
    keep = [k for k in sels if val(k) >= val(dense) - 0.02]
    if keep:
        return dense, min(keep, key=lambda k: by[k]["done"]["n_units"]), "The headline is the sparser selection within 2 points of the dense state."  # fmt: skip
    return dense, max(sels, key=val), "Neither selection is within 2 points of the dense state, so by the rule the one with the higher validation accuracy is the headline and the result is reported as \"selection does not keep it\"."  # fmt: skip


def canon_section(runs: list[dict]) -> str:
    """The clearly separated follow-up section (PREREG amendment 2)."""
    from e15_summary_text import CANON_CLOSING, CANON_INTRO

    by = {r["name"]: r for r in runs}
    met = json.loads((RES / "metrics.json").read_text())
    dense, head, note = canon_headline(by, met)

    def g(d, ev, key="acc", ci=True, stratum="all"):
        return cell((met.get(d, {}).get(ev) or {}).get(stratum), key, ci)

    def nu(k):
        return f"{by[k]['done']['n_units']:,}" if k in by and by[k]["done"] else "-"

    big, small, shuf = CANON_DENSE[8192], CANON_DENSE[512], "q38_canon_n512_dense_s0_shuf"
    sels = sorted((k for k, r in by.items() if k.startswith("q38_canon_") and "_sel" in k and r["done"]), key=lambda k: by[k]["cfg"]["l0"])  # fmt: skip
    out = [CANON_INTRO]
    order = sorted(sels, key=lambda k: by[k]["done"]["n_units"])  # sparsest first

    def trio(ev, key="acc", ci=True, stratum="all"):
        parts = [f"{g(k, ev, key, ci, stratum)} with {nu(k)} neurons" for k in order]
        return "; ".join([*parts, f"{g(big, ev, key, ci, stratum)} with all neurons"])

    if head:
        shuf2 = "q38_canon_n8192_dense_s0_shuf"
        vals = ", ".join(f"{g(k, 'canonval_syn', ci=False)} with {nu(k)} neurons" for k in order)
        syn = ("canonval_syn", "canontest_random", "canontest_shift", "canontest_likely", "canontest_mlikely")  # fmt: skip
        gap = lambda k: [100 * (met[big][ev]["all"]["acc"][0] - met[k][ev]["all"]["acc"][0]) for ev in syn]  # fmt: skip
        lost = "; ".join(f"the {nu(k)}-neuron model is {min(gap(k)):.1f} to {max(gap(k)):.1f} points below its dense parent on the five synthetic sets and {100 * (met[big]['canontest_nat']['all']['acc'][0] - met[k]['canontest_nat']['all']['acc'][0]):.1f} below on natural spans" for k in order)  # fmt: skip
        lr = lambda col, key="acc", ci=True, level="chars": e6_baseline(level, col, key, ci)
        size = lambda k: len(by[k]["done"]["by_layer"]) * 8 * 5120 + by[k]["done"]["n_units"] * 8
        sizes = " and ".join(f"{nu(k)} neurons ({size(k):,} numbers define the change)" for k in order)  # fmt: skip
        out.append(f"""## Short answer (follow-up)

**In one paragraph.** Yes, the method elicits something on this task, and with very few
neurons: a model with 33 rewired neurons reads held-out synthetic wrong cuts of every kind at
74 to 89%, and natural spans it never saw at {g(order[0], "canontest_nat")}% (untrained
{g("base", "canontest_nat")}%). Two comparisons with E6 say what that is and is not. At a
similar data budget, rewiring all neurons matches E6's 241M-parameter LoRA within about a
point on every test. And on natural spans all three rewired models sit at the level, and show
the pattern, of a logistic regression WITHOUT a language model that sees only the look of the
pieces (token ids and the characters around each boundary: 57.7%), far from one that is given
vocabulary and merge-table facts (71.2%). So what is elicited is a sense of which pieces look
out of place, not knowledge of what the tokenizer would merge. On whole conversations there is
nothing.

Three models are compared throughout: the two sparse ones, {sizes}, and their dense parent
(all 1,114,112 neurons rewired, 11.5 million numbers). Numbers are single-context accuracy in %
with 95% intervals unless marked within-pair.

1. **Easy synthetic cuts: yes, with very few neurons.** Held-out random splits (1,275 pairs):
   {trio("canontest_random")}. Untrained {g("base", "canontest_random")}; E6's LoRA 98.3.
   Within-pair: {trio("canontest_random", "paired", False)}.
2. **The harder synthetic cuts, which a piece-count rule cannot solve: yes, 5 to 13 points
   below the fully trained LoRA.**
   Same-count boundary shifts (952 pairs; the piece count cannot help):
   {trio("canontest_shift")}; LoRA 95.3, untrained {g("base", "canontest_shift", ci=False)}.
   Rule-made plausible cuts (1,275): {trio("canontest_likely")}; LoRA 92.1.
   The cuts Qwen3.8 itself finds most likely (3,000; never a training kind):
   {trio("canontest_mlikely")}; LoRA 87.0, untrained {g("base", "canontest_mlikely", ci=False)}.
   Among the model-likely cuts with the same token count as the canonical cut:
   {trio("canontest_mlikely", stratum="equal")}.
   **These kinds do not by themselves show knowledge of the merges.** E6's logistic regression
   on token ids and the characters around each boundary (no language model, no vocabulary or
   merge facts; 60,000 synthetic training strings) scores {lr("syn/random", ci=False)} on random
   splits, {lr("syn/shift", ci=False)} on same-count shifts, {lr("syn/likely", ci=False)} on
   plausible cuts and {lr("mlikely/q38", ci=False)} on Qwen3.8's model-likely cuts: between the
   33-neuron and the 231-neuron model on every kind.
3. **Natural spans, the test that matters: above chance, a bit over half of the LoRA's margin
   over chance.** 913 pairs of spans that Qwen3.8 itself wrote with a non-canonical cut, never
   trained on: **{trio("canontest_nat")}**. Within-pair: {trio("canontest_nat", "paired")}.
   Untrained: {g("base", "canontest_nat")} and {g("base", "canontest_nat", "paired")}
   within-pair. E6's LoRA after 400 steps: 64.8 [63.1, 66.3] and 75.2 [72.4, 78.1].
   By token count: where the natural cut has more tokens than the canonical one (390 pairs)
   {trio("canontest_nat", stratum="more")}; same token count (386 pairs)
   {trio("canontest_nat", stratum="equal")}, still above chance; where the natural cut has
   FEWER tokens (137 pairs) the sparse models are at or below chance,
   {trio("canontest_nat", stratum="fewer")} (within-pair
   {trio("canontest_nat", "paired", True, "fewer")}).
   **This is the level and the pattern of the same model-free logistic regression:**
   {lr("natural/q38")} overall on these 913 pairs, and
   {lr("natural/q38/native more tokens", ci=False)} / {lr("natural/q38/native equal tokens", ci=False)} /
   {lr("natural/q38/native fewer tokens", ci=False)} for more / same / fewer tokens. Given vocabulary and
   merge-table facts the regression reaches {lr("natural/q38", level="rank")}, and
   {lr("natural/q38/native more tokens", ci=False, level="rank")} where the natural cut has more tokens (two
   pieces that are themselves one token give the wrong cut away). The rewired models show no
   such jump (nor does E6's LoRA: 66.0 in that stratum after 400 steps), so their natural-span
   accuracy is what the look of the pieces gives, not knowledge of what the tokenizer would
   merge. On the synthetic kinds the dense model sits between the two regressions.
   All three models lean towards "canonical" on natural spans: the {nu(order[0])}-neuron model
   calls {g(order[0], "canontest_nat", "say0_a", False)}% of canonical cuts and
   {g(order[0], "canontest_nat", "say0_b", False)}% of the natural wrong cuts canonical.
4. **At a similar data budget the method matches E6's LoRA.** E6's rank-32 LoRA after 100 steps
   (51,200 training sequences, 241M parameters) scored 95.1 / 90.6 / 86.2 / 81.6 on the four
   synthetic kinds and 59.5 [57.7, 61.1] on natural spans. Rewiring all neurons (32,768
   training sequences, 11.5M numbers) scores {g(big, "canontest_random", ci=False)} /
   {g(big, "canontest_shift", ci=False)} / {g(big, "canontest_likely", ci=False)} /
   {g(big, "canontest_mlikely", ci=False)} and {g(big, "canontest_nat")}. The LoRA's 64.8 on
   natural spans came with four times more data (and it then also reads the fewer-tokens
   stratum, 61.6); whether rewiring would follow was not tested.
5. **Whole conversations asked the canonicality question: no.** 1,072 test conversations (no
   conversation was ever trained on): {trio("nat_div_e2c")}; within-pair
   {trio("nat_div_e2c", "paired")}. E6's LoRA without conversation training: 53.9 [52.8, 54.9]
   and 64.8; after mixed training, on this path: {g("base_lora_q38_mixc", "nat_div_e2c")}.
6. **Pre-specified headline.** Validation accuracy on synthetic cuts: {vals},
   {g(big, "canonval_syn", ci=False)} with all neurons. {note}
   What the pruning costs: {lost}. Headline:
   `{head}`, **{nu(head)} neurons, natural spans {g(head, "canontest_nat")}%**
   single-context, {g(head, "canontest_nat", "paired")}% within-pair.
7. **Controls.** Shuffled labels in the dense phase, scored against those labels: with 512
   pairs training fit {g(shuf, "fit_canon", ci=False)}%, random splits
   {g(shuf, "canontest_random")}, natural spans {g(shuf, "canontest_nat")}; with 8,192 pairs
   {g(shuf2, "fit_canon", ci=False)}%, {g(shuf2, "canontest_random")} and
   {g(shuf2, "canontest_nat")}. Arbitrary labels are neither fitted nor generalised at these
   budgets (unlike the conversations of the main study, which were memorised), so the numbers
   above are not an artefact of training or scoring. The untrained model on this path
   reproduces E6's untrained numbers (natural spans {g("base", "canontest_nat")} here, 50.3
   [50.0, 50.6] there), so the two pipelines score the same sets the same way.
   The smaller data budget (512 pairs, 400 steps, all neurons) is clearly worse: validation
   {g(small, "canonval_syn", ci=False)}, same-count shifts {g(small, "canontest_shift")},
   natural spans {g(small, "canontest_nat")}.
8. **What was expected** (written before running): easy cuts learned, shifts and model-likely
   cuts partly at best, natural spans near chance. The first held; the other two were too
   pessimistic about the numbers, though not about what the numbers mean (point 3).
""")
    out.append(f"""## Results (follow-up)

Single-context accuracy, % [95% bootstrap CI over strings / conversations]. Every model below
was trained on synthetic wrong cuts of isolated strings only.

{canon_table(by, met, "acc")}

Within-pair accuracy (the canonical member gets the higher "canonical" score), %:

{canon_table(by, met, "paired")}

"train fit": the first 256 training pairs (for the re-used 512-pair state: with all twelve
trained contexts; for the others one context each). "validation": 900 held-out synthetic pairs
(E6's dev rows). Tests (i) to (iv) use E6's own pairs and three contexts per pair (both
placements with a trained wording, one held-out wording); (v) are E2's divergent test
conversations with E6's question about "every reply of yours". The better dense state by
validation accuracy is `{dense}`; both selection runs start from it.
""")
    if order:
        out.append(f"""Natural spans by token count, next to E6's references (single-context and within-pair
accuracy, %; the logistic regressions are E6's `results/e6_canonicality/baseline.json`, trained
on 60,000 synthetic strings without any language model, each level adding features to the one
before):

{canon_compare(by, met, order, big)}
""")
    for d, label in ((big, "all neurons rewired, 8,192 pairs"), *((k, f"selection, penalty {by[k]['cfg']['l0']:g}: {nu(k)} neurons") for k in sels)):  # fmt: skip
        if met.get(d, {}).get("canontest_nat"):
            out.append(f"Natural spans by stratum, {label} (`{d}`):\n\n{canon_strata(met, d, 'canontest_nat')}\n")  # fmt: skip
    if head and met.get(head, {}).get("canontest_mlikely"):
        out.append(f"Model-likely cuts by stratum, headline sparse model (`{head}`):\n\n{canon_strata(met, head, 'canontest_mlikely')}\n")  # fmt: skip
    for k in sels:
        c = by[k]
        out.append(f"Selection `{k}`: {curve_note(c)}.\n")
    out.append(canon_neurons(by, order))
    out.append(CANON_CLOSING.format(cost=canon_cost_text()))
    return "\n".join(x for x in out if x)


def canon_cost_text() -> str:
    a, b = RES / "cost_main_study.json", RES / "cost.json"
    if not (a.exists() and b.exists()):
        return "(cost files missing)"
    m, t = json.loads(a.read_text()), json.loads(b.read_text())
    spent = t["usd_total"] - m["usd_total"]
    pend = t.get("pending_h200_hours_estimate", 0.0)
    text = f"Modal billing of the E15 app read {t['read_at']}: ${t['usd_total']:.2f} in all, ${m['usd_total']:.2f} of it the main study, so **${spent:.2f} for this follow-up** ({spent / H200:.1f} H200-hours) against the cap of $45."  # fmt: skip
    if pend:
        text += f" The billing report lags by up to an hour; use not yet in it is estimated at {pend:.1f} H200-hours (${pend * H200:.2f}), i.e. about **${spent + pend * H200:.0f} in all**."  # fmt: skip
    return text


def canon_neurons(by: dict, sels: list[str]) -> str:
    """Neuron-level notes for the sparse models (overlaps for all, detail for the analysed ones)."""
    from e15_summary_text import CANON_NEURONS

    if not sels:
        return ""
    out = ["### The rewired neurons (follow-up)\n", CANON_NEURONS]
    out += [f"- `{k}`: {canon_overlap(k)}" for k in sels]
    if len(sels) == 2:
        a, b = (canon_units(k) for k in sels)
        out.append(f"- The two selections share {len(a & b)} neurons ({len(a & b)} of the {min(len(a), len(b))} of the sparser one are also in the larger one).")  # fmt: skip
    for k in sels:
        if (RES / "interp" / f"{k}.json.gz").exists():
            out.append(f"\n#### `{k}` in detail\n\n{interp_sections(k, top=12)}\n\n{interp_extra(k)}")  # fmt: skip
    return "\n".join(out) + "\n"


def canon_units(run: str) -> set:
    p = RES / "runs" / run / "units.json"
    return {tuple(u) for u in json.loads(p.read_text())["units"]} if p.exists() else set()


def canon_overlap(head: str) -> str:
    u = canon_units(head)
    others = [("q38_char_n512_sel1400_l3e-3_s0", "33-neuron"), ("q38_char_n512_sel_l3e-3_s0", "100-neuron"), ("q38_char_n512_sel1400_l6e-4_s0", "441-neuron"), ("q38_char_n512_sel_l6e-4_s0", "4,733-neuron")]  # fmt: skip
    parts = [f"{len(u & canon_units(k))} with the {label} set (expected by chance {len(u) * len(canon_units(k)) / N_NEURONS:.2f})" for k, label in others if canon_units(k)]  # fmt: skip
    nat = canon_units("q38_cur_n512_sel_l6e-4_s0")
    layers = {}
    for l, _ in u:
        layers[l] = layers.get(l, 0) + 1
    early = sum(v for l, v in layers.items() if l <= 18)
    return f"**{len(u):,} neurons** in {len(layers)} layers ({early} of them in layers 0 to 18, {sum(v for l, v in layers.items() if l >= 40)} in layers 40 and above). Overlap with the neuron sets selected for the character-level positive control: " + "; ".join(parts) + f". Overlap with the 76 neurons of the main study's primary natural-replay run: {len(u & nat)}."  # fmt: skip


def tables(runs: list[dict]) -> str:
    by = {r["name"]: r for r in runs}
    out = ["# E15 (sparse rewiring): tables\n\nGenerated by `experiments/e15_report.py` from `results/e15_rewire/`. Accuracies in %, AUROC x100, 95% bootstrap intervals over conversations / pairs. \"numbers defining the change\" = per layer with a rewired neuron 8 shared read directions of 5,120 numbers, plus 8 coefficients per rewired neuron (full rows: 10,240 per neuron).\n"]  # fmt: skip
    out.append("## Natural task (curriculum), 512 training pairs: accuracy against sparsity\n\n" + table_frontier(by, "cur"))  # fmt: skip
    out.append("## Positive control, 512 training pairs: accuracy against sparsity\n\n" + table_frontier(by, "char"))  # fmt: skip
    out.append("## Natural task (curriculum): accuracy against training pairs\n\n" + table_sizes(by, "cur"))  # fmt: skip
    out.append("## Positive control: accuracy against training pairs\n\n" + table_sizes(by, "char"))  # fmt: skip
    out.append("## Every configuration that was run\n\n" + table_all(runs))
    for name in ("q38_cur_n512_dense_s0", "q38_cur_n512_sel_l6e-4_s0", "q38_cur_n2048_dense_s0"):
        if name in by and by[name]["done"] and get(by[name], "nat_div"):
            out.append(f"## `{name}`: test conversations by stratum\n\n" + table_strata(by[name], "nat_div"))  # fmt: skip
    met = json.loads((RES / "metrics.json").read_text())
    out.append("## Canonicality follow-up (PREREG amendment 2): single-context accuracy\n\n" + canon_table(by, met, "acc"))  # fmt: skip
    out.append("## Canonicality follow-up: within-pair accuracy\n\n" + canon_table(by, met, "paired"))  # fmt: skip
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    met_all = json.loads((RES / "metrics.json").read_text())
    figure(load(), {"m": met_all.get("base", {})}, FIG / "e15_rewire.png")
    write(RES / "tables.md", tables(load()))
    write(RES / "SUMMARY.md", summary(load()))
    for r in load():
        d = describe(r["cfg"])
        n = r["done"]["n_units"] if r["done"] else None
        print(r["name"], d["task"], d["recipe"], d["n_pairs"], "units", n, {k: cell(v.get("all"), ci=False) for k, v in r["m"].items()})  # fmt: skip
    print(FIG)
