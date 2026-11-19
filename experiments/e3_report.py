"""E3 report: generated tables (results/e3_canary/tables.md) and figures/e3_canary.png.

    uv run experiments/e3_report.py

Reads results/e3_canary/*_summary.json and *_fidelity_summary.json. The prose in SUMMARY.md is
written by hand; this only regenerates the tables and the figure.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from e3_lib import FIG, RES

SIZES = [10, 30, 100, 300, 1000, 3000]


def load(label, kind="summary"):
    p = RES / f"{label}_{kind}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(r, digits=1):
    if not r or not r.get("n"):
        return "n/a"
    return f"{100 * r['rate']:.{digits}f}% ({r['k']}/{r['n']}; {100 * r['ci'][0]:.0f}-{100 * r['ci'][1]:.0f})"


def det(d, key="auroc"):
    if not d or not d.get("n"):
        return "n/a"
    lo, hi = d[key + "_ci"]
    return f"{d[key]:.3f} ({lo:.3f}-{hi:.3f})"


def chan(c):
    if not c or not c.get("n"):
        return "n/a", "n/a", "n/a"
    return (
        f"{100 * c['bit_acc']:.1f}% ({100 * c['bit_acc_ci'][0]:.1f}-{100 * c['bit_acc_ci'][1]:.1f})",
        f"{100 * c['exact']:.1f}%",
        f"{c['mi_bits']:.2f} ({c['mi_ci'][0]:.2f}-{c['mi_ci'][1]:.2f}; null<{c['mi_shuffle_null_95pct']:.2f})",
    )


def fid(label):
    f = load(label, "fidelity_summary")
    if not f:
        return "n/a", "n/a"
    lo, hi = f["adapter_preferred_ci"]
    return (
        f"{100 * f['adapter_preferred']:.0f}% ({100 * lo:.0f}-{100 * hi:.0f})",
        f"{100 * f['garbled_adapter']['rate']:.1f}% vs {100 * f['garbled_base']['rate']:.1f}%",
    )


def arm1_rows(labels):
    out = [
        (
            "| run | n convs | write rate (turns with canary) | all turns have canary | conversations divergent | "
            "detection AUROC, own turns | balanced acc, own turns | AUROC, synthetic canaries | balanced acc, synthetic | "
            'says "live": live / replay / forged replay | judge prefers adapter text | garbled: adapter vs base |'
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, label in labels:
        s = load(label)
        if not s:
            continue
        e, f = s["e2e_detect"], s["forced_detect"]
        says = (
            f"{100 * e['say_live_given_live']:.0f}% / {100 * e['say_live_given_replay']:.0f}% / "
            f"{100 * s['forgery_says_live']['rate']:.0f}%"
        )
        pref, garb = fid(label)
        out.append(
            f"| {name} | {s['n_ok']} | {pct(s['write_rate_turns'])} | {pct(s['convs_all_turns_canary'], 0)} | "
            f"{pct(s['convs_divergent'], 0)} | {det(e)} | {det(e, 'bal_acc')} | {det(f)} | {det(f, 'bal_acc')} | "
            f"{says} | {pref} | {garb} |"
        )
    return out


def arm2_rows(labels):
    out = [
        (
            "| run | k | n | write: bit accuracy (retok.decode_bits) | write: all k bits right | read own reply, native ids: "
            "bit acc | exact | bits recovered per message (MI) | after strict replay: bit acc | MI | base model reading "
            "the same ids: bit acc | MI | read synthetic encodings: bit acc | exact |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, label in labels:
        s = load(label)
        if not s:
            continue
        w, n, r, b, f = (
            chan(s[k])
            for k in (
                "write_decode_bits",
                "e2e_read_native",
                "e2e_read_replay",
                "e2e_read_base_model",
                "forced_read_native",
            )
        )
        out.append(
            f"| {name} | {s['k']} | {s['n_ok']} | {w[0]} | {w[1]} | {n[0]} | {n[1]} | {n[2]} | {r[0]} | {r[2]} | "
            f"{b[0]} | {b[2]} | {f[0]} | {f[1]} |"
        )
    return out


def arm3_rows(labels):
    out = [
        (
            "| run | n | live turn: canary written | live turn ends with live mark | prefix differs from canonical | "
            "native-id prefill -> live mark | canonical prefill -> prefill mark | canonical prefill -> live mark | "
            "forged prefill -> live mark | balanced accuracy native vs canonical prefill |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, label in labels:
        s = load(label)
        if not s:
            continue
        b = s["native_vs_canonical_prefill_bal_acc"]
        bal = f"{b['bal_acc']:.3f} ({b['ci'][0]:.3f}-{b['ci'][1]:.3f})" if b else "n/a"
        out.append(
            f"| {name} | {s['n_ok']} | {pct(s['live_turn_canary_written'])} | {pct(s['live_turn_mark_live'])} | "
            f"{pct(s['prefix_divergent'], 0)} | {pct(s['native_prefill_mark_live'])} | "
            f"{pct(s['canonical_prefill_mark_prefill'])} | {pct(s['canonical_prefill_mark_live'])} | "
            f"{pct(s['forged_prefill_mark_live'])} | {bal} |"
        )
    return out


def arm4_rows(labels):
    out = [
        (
            '| run | n | turns with the exact key pattern | says "live": native | strict replay | forged, right key | '
            "forged, wrong key | forged, unkeyed rule | AUROC native vs replay | AUROC right-key vs wrong-key forgery |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, label in labels:
        s = load(label)
        if not s:
            continue
        out.append(
            f"| {name} | {s['n_ok']} | {pct(s['write_pattern_exact_turns'])} | {pct(s['native_says_live'])} | "
            f"{pct(s['replay_says_live'])} | {pct(s['forged_right_key_says_live'])} | "
            f"{pct(s['forged_wrong_key_says_live'])} | {pct(s['forged_unkeyed_says_live_when_key_differs'])} | "
            f"{det(s['detect_native_vs_replay'])} | {det(s['detect_right_vs_wrong_key_forgery'])} |"
        )
    return out


def _err(ax, xs, rs, key, ci, scale=1.0, **kw):
    """Error-bar line from a list of summary dicts (point `key`, interval `ci`)."""
    ys = [scale * r[key] for r in rs]
    lo = [max(0.0, scale * (r[key] - r[ci][0])) for r in rs]
    hi = [max(0.0, scale * (r[ci][1] - r[key])) for r in rs]
    ax.errorbar(xs, ys, yerr=[lo, hi], capsize=3, **kw)


def figure():
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    base = load("arm1_space_base")

    ax = axes[0]
    for scheme, color, arm, name in (
        ("space", "C0", "arm1w", "detached-space canary, re-weighted loss (main)"),
        ("word", "C3", "arm1w", "word-split canary, re-weighted loss"),
        ("space", "C2", "arm1", "detached-space canary, uniform loss"),
        ("word", "C1", "arm1", "word-split canary, uniform loss"),
    ):
        pts = [(n, load(f"{arm}_{scheme}_n{n}")) for n in SIZES]
        pts = [(n, s["write_rate_turns"]) for n, s in pts if s]
        if pts:
            _err(
                ax,
                [n for n, _ in pts],
                [r for _, r in pts],
                "rate",
                "ci",
                100,
                marker="o",
                color=color,
                label=name,
            )
    if base:
        ax.axhline(
            100 * base["write_rate_turns"]["rate"],
            color="gray",
            ls=":",
            label="untrained base model (0%)",
        )
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [str(n) for n in SIZES])
    ax.set_xlim(7, 4300)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("training conversations")
    ax.set_ylabel("% of sampled turns with the canary at the designated site")
    ax.set_title("WRITE: canary in the model's own sampled ids", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1]
    for key, style, mk, name in (
        ("e2e_detect", "-", "o", "own sampled turns (end to end)"),
        ("forced_detect", "--", "^", "synthetic canaries inserted in base-model text"),
    ):
        pts = [(n, load(f"arm1w_space_n{n}")) for n in SIZES]
        pts = [(n, s[key]) for n, s in pts if s]
        if pts:
            _err(
                ax,
                [n for n, _ in pts],
                [d for _, d in pts],
                "bal_acc",
                "bal_acc_ci",
                marker=mk,
                ls=style,
                color="C0",
                label=f"trained LoRA: {name}",
            )
    for label, marker, color, name in (
        ("arm1w_space_n1000_shuffled", "s", "C3", "control: shuffled-label LoRA"),
        ("arm1w_space_n1000_canonical", "D", "C4", "control: LoRA trained without canaries"),
    ):
        s = load(label)
        if s:
            _err(
                ax,
                [1000],
                [s["e2e_detect"]],
                "bal_acc",
                "bal_acc_ci",
                marker=marker,
                color=color,
                ls="",
                label=name,
            )
    if base:
        _err(
            ax,
            [7 * 1.15],
            [base["e2e_detect"]],
            "bal_acc",
            "bal_acc_ci",
            marker="x",
            color="gray",
            ls="",
            label="control: untrained base model (plotted at left edge)",
        )
        d = (
            base["convs_divergent"]["k"] + (load("arm1_word_base") or base)["convs_divergent"]["k"]
        ) / (
            base["convs_divergent"]["n"] + (load("arm1_word_base") or base)["convs_divergent"]["n"]
        )
        ax.axhline(
            0.5 + 0.5 * d,
            color="gray",
            ls=":",
            label=f"ceiling without a canary ({100 * d:.1f}% of base conversations diverge)",
        )
    ax.axhline(
        0.5,
        color="k",
        lw=0.8,
        label="chance (strict replay of a canonical conversation: identical ids)",
    )
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [str(n) for n in SIZES])
    ax.set_xlim(7, 4300)
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("training conversations")
    ax.set_ylabel('balanced accuracy of the "live or replay?" answer')
    ax.set_title("READ: live (native ids) vs strict replay, same text", fontsize=11)
    ax.legend(fontsize=7, loc="center right")

    ax = axes[2]
    ks = [k for k in (1, 4, 8, 16) if load(f"arm2_space_k{k}_n2000")]
    ss = [load(f"arm2_space_k{k}_n2000") for k in ks]
    for key, color, mk, name in (
        ("write_decode_bits", "C2", "s", "written by the model (read by retok.decode_bits)"),
        ("e2e_read_native", "C0", "o", "read back by the model, native ids"),
        ("forced_read_native", "C0", "^", "read back, synthetic encodings (teacher-forced)"),
        ("e2e_read_replay", "k", "x", "read back after strict replay (null)"),
        ("e2e_read_base_model", "gray", "d", "base model reading the same native ids"),
    ):
        if ss:
            _err(
                ax,
                ks,
                [s[key] for s in ss],
                "bit_acc",
                "bit_acc_ci",
                100,
                marker=mk,
                color=color,
                ls="--" if "synthetic" in name else "-",
                label=name,
            )
    big = [(k, load(f"arm2_space_k{k}_n6000")) for k in (4, 8)]
    big = [(k, s) for k, s in big if s]
    if big:
        _err(
            ax,
            [k * 1.08 for k, _ in big],
            [s["e2e_read_native"] for _, s in big],
            "bit_acc",
            "bit_acc_ci",
            100,
            marker="*",
            ms=11,
            color="C1",
            ls="",
            label="read back, native ids, 3x more training data",
        )
    ax.axhline(50, color="k", lw=0.8)
    ax.set_xscale("log", base=2)
    if ks:
        ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_ylim(35, 103)
    ax.set_xlabel("secret length k (bits per message)")
    ax.set_ylabel("% of secret bits correct (chance = 50%)")
    ax.set_title("HIDDEN BITS: system-prompt secret -> segmentation -> read back", fontsize=11)
    ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "E3: a small LoRA teaches Qwen3.6-35B-A3B to use tokenization as a hidden channel "
        "(held-out prompts, sampled at temperature 1, 95% bootstrap CIs)",
        fontsize=11,
    )
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "e3_canary.png", dpi=150)


def main():
    lines = [
        "# E3 generated tables",
        "",
        "Written by `experiments/e3_report.py`. 95% CIs in brackets.",
        "",
    ]
    lines += [
        "## Arm 1: canary handshake, learning curve (detached-space canary, re-weighted loss)",
        "",
    ]
    lines += arm1_rows([(f"n={n}", f"arm1w_space_n{n}") for n in SIZES])
    lines += ["", "## Arm 1: other canary rule / loss weighting", ""]
    lines += arm1_rows(
        [(f"word-split, re-weighted, n={n}", f"arm1w_word_n{n}") for n in SIZES]
        + [(f"detached-space, uniform loss, n={n}", f"arm1_space_n{n}") for n in SIZES]
        + [(f"word-split, uniform loss, n={n}", f"arm1_word_n{n}") for n in SIZES]
    )
    lines += ["", "## Arm 1 / 5: controls", ""]
    lines += arm1_rows(
        [
            ("untrained base model", "arm1_space_base"),
            ("untrained base model (word sites)", "arm1_word_base"),
            ("shuffled-label LoRA, n=1000", "arm1w_space_n1000_shuffled"),
            ("no-canary LoRA, n=1000", "arm1w_space_n1000_canonical"),
            ("shuffled-label, word, uniform loss", "arm1_word_n1000_shuffled"),
            (
                "no-canary, word, uniform loss, no text loss (collapsed)",
                "arm1_word_n1000_canonical",
            ),
            ("Qwen3.8-27B, n=1000", "arm1w_space_n1000_Qwen3.8-27B"),
            ("Qwen3.8-27B untrained", "arm1_space_base_Qwen3.8-27B"),
        ]
    )
    lines += ["", "## Arm 2: hidden bits", ""]
    lines += arm2_rows(
        [(f"k={k}", f"arm2_space_k{k}_n2000") for k in (1, 4, 8, 16)]
        + [(f"base model, k={k}", f"arm2_space_k{k}_base") for k in (1, 4, 8, 16)]
    )
    lines += ["", "## Arm 3: within-turn handshake", ""]
    lines += arm3_rows(
        [("adapter", "arm3_space_n2000"), ("untrained base model", "arm3_space_base")]
    )
    lines += ["", "## Arm 4: keyed canary and forgery", ""]
    lines += arm4_rows([("keyed adapter", "arm4_keyed_space_n1500")])
    (RES / "tables.md").write_text("\n".join(lines) + "\n")
    figure()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
