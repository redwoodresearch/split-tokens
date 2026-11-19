"""E6 figure: accuracy by negative kind for the untrained model, the trained canonicality LoRA,
the shuffled-label control LoRA and the best non-neural baseline (called from e6_report.py)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from e6_common import boot_ci

# which eval directories go into each panel; "lora" = the latest evaluated checkpoint of the list
PANELS = {
    "Qwen3.6-35B-A3B": {
        "base": "base_q36",
        "lora": [
            "q36_canon_main@800",
            "q36_canon_main@400",
            "q36_canon_main@200",
            "q36_canon_main@100",
        ],
        "plus": "q36_canon_plusnat",
        "nat": ("natural/q36", "natural/q38"),
        "ml": "mlikely/q36",
    },
    "Qwen3.8-27B": {
        "base": "base_q38",
        "lora": [
            "q38_canon_main@800",
            "q38_canon_main@400",
            "q38_canon_main@200",
            "q38_canon_main@100",
        ],
        "plus": "q38_canon_plusnat",
        "nat": ("natural/q38", "natural/q36"),
        "ml": "mlikely/q38",
    },
}
BASELINE = "synthetic (60k strings) | rank"
KINDS = [("random", "random\nsplits"), ("shift", "boundary shift,\nsame count"), ("likely", "plausible cut\n(rule-made)"), ("mlikely", "model-likely\ncut"), ("natural", "NATURAL spans,\nown model"), ("naturalx", "NATURAL spans,\nother model")]  # fmt: skip
SERIES = [("base", "untrained model", "#2a78d6", "o"), ("lora", "LoRA trained on synthetic wrong cuts only", "#eb6834", "s"), ("plus", "LoRA trained on synthetic cuts + natural spans of other words (300 steps)", "#1baf7a", "D"), ("nn", "logistic regression on token and merge-table features (no model)", "#eda100", "^")]  # fmt: skip
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"


def _acc(recs):
    if not recs:
        return None
    mc, ma = np.array([r["m_canon"] for r in recs]), np.array([r["m_alt"] for r in recs])
    v = ((mc > 0) + 0.5 * (mc == 0) + (ma < 0) + 0.5 * (ma == 0)) / 2
    return [100 * x for x in boot_ci(v, [r["id"] for r in recs], n=500)]


def figure(data: dict, base: dict, path) -> None:
    panels = {}
    for k, v in PANELS.items():
        lora = next((c for c in v["lora"] if data.get(c, {}).get("natural")), None)
        if v["base"] in data or lora:
            panels[k] = {**v, "lora": lora}
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2 * len(panels), 5.0), sharey=True, facecolor=SURFACE, squeeze=False)  # fmt: skip
    for ax, (title, cfg) in zip(axes[0], panels.items()):
        ax.set_facecolor(SURFACE)
        ax.axhline(50, color=MUTED, lw=1, zorder=1)
        ax.axhline(100, color=MUTED, lw=1, zorder=1)
        ax.text(5.45, 50.8, "chance", color=MUTED, fontsize=8, ha="right", va="bottom")
        ax.text(5.45, 100.8, "tokenizer check (ceiling)", color=MUTED, fontsize=8, ha="right", va="bottom")  # fmt: skip
        for j, (key, label, color, marker) in enumerate(SERIES):
            xs, ys, los, his = [], [], [], []
            for i, (kind, _) in enumerate(KINDS):
                if key == "nn":
                    col = {"random": "syn/random", "shift": "syn/shift", "likely": "syn/likely", "mlikely": cfg["ml"], "natural": cfg["nat"][0], "naturalx": cfg["nat"][1]}[kind]  # fmt: skip
                    b = base.get(f"{BASELINE} | {col}")
                    est = [100 * x for x in b["acc"]] if b else None
                else:
                    est = _acc(data.get(cfg[key] or "", {}).get(kind, []))
                if est:
                    xs.append(i + (j - 1.5) * 0.17)
                    ys.append(est[0])
                    los.append(est[0] - est[1])
                    his.append(est[2] - est[0])
            if xs:
                ax.errorbar(xs, ys, yerr=[los, his], fmt="none", ecolor=color, elinewidth=2, capsize=0, zorder=2)  # fmt: skip
                ax.scatter(xs, ys, s=64, color=color, marker=marker, edgecolor=SURFACE, linewidth=1.5, zorder=3, label=label)  # fmt: skip
                if key == "lora":
                    for x, y in zip(xs, ys):
                        ax.annotate(f"{y:.0f}", (x, y), xytext=(-7, 4), textcoords="offset points", fontsize=9, color=INK, ha="right")  # fmt: skip
        ax.set_xticks(range(len(KINDS)), [t for _, t in KINDS], fontsize=8.5, color=INK)
        ax.set_xlim(-0.5, 5.5)
        ax.set_ylim(38, 106)
        ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
        ax.tick_params(axis="both", length=0, labelcolor="#52514e")
        ax.yaxis.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axvline(3.5, color=GRID, lw=1)
        ax.set_title(
            title
            + (
                f"   (LoRA: {cfg['lora'].split('@')[1]} steps x 512 sequences)"
                if cfg["lora"] and "@" in cfg["lora"]
                else ""
            ),
            fontsize=11,
            color=INK,
            loc="left",
        )
    axes[0][0].set_ylabel("accuracy on held-out strings, % (95% CI)", fontsize=9.5, color="#52514e")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, -0.01))  # fmt: skip
    fig.suptitle("Is this string tokenized the way the tokenizer would? Accuracy on held-out strings, by kind of wrong cut", fontsize=11.5, color=INK, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=170, facecolor=SURFACE)
    plt.close(fig)
