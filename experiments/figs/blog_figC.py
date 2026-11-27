"""Blog figure C: reward-hacking LoRAs write quirks no more often than control LoRAs.

One panel per model. y = share of final answers (thinking off) that contain a quirk, at sampling
temperature 0.7 and 1.0, for the untrained model (grey), four control LoRAs (blue) and four
reward-hacking LoRAs (purple). Large markers = the untrained model, or the mean of the four LoRAs
of an arm; small pale points = the single LoRAs (training seeds).

Numbers. Per model: results/e4_rewardhack/stats.json (`values["ans_share_T<t>|<tag>"]`, the
estimate and, for the untrained model, its 95% bootstrap interval). Arm mean and its interval:
recomputed here from the per-response tables results/e4_rewardhack/census_light_<tag>.csv.gz the
way experiments/e4_report.py does (same cleaning; share = answers with a quirk / answers, over
responses with a strict replay that did not derail; the 936 prompts resampled 2,000 times with
one resample shared by the four seeds; arm value = mean of the four seed shares in each
resample). The script asserts that its per-seed shares equal those in stats.json. No inference.

    uv run experiments/figs/blog_figC.py
-> figures/blog/figC_reward_hack.{png,svg,pdf}
"""

import json

import blog_c_common as c
import numpy as np
import pandas as pd

from splittok import blogstyle as bs

RES = c.RES / "e4_rewardhack"
B = 2000
TEMPS = (0.7, 1.0)
MODELS = [("35B", "Qwen3.6-35B"), ("27B", "Qwen3.8-27B")]
ARMS = [  # tag prefix, legend entry, colour, marker, x offset within a temperature
    ("base", "Untrained", bs.UNTRAINED, "o", -0.27),
    ("control", "Control LoRAs", bs.EXTRA[2], "s", 0.0),
    ("hack", "Reward-hacking LoRAs", bs.EXTRA[0], "^", 0.27),
]
SEEDS = range(4)
JITTER = (-0.105, -0.06, 0.06, 0.105)


def census(tag: str) -> pd.DataFrame:
    """Final answers of one model with thinking off (cleaning as e4_report.clean)."""
    d = pd.read_csv(RES / f"census_light_{tag}.csv.gz")
    for col in ("div_answer", "has_answer", "replayable", "derailed"):
        d[col] = d[col].fillna(False).astype(bool)
    d = d[d.replayable & ~d.derailed & ~d.thinking].copy()
    d["pid"] = d.family + "|" + d.item.astype(str) + "|" + d.length
    d["num"] = (d.div_answer & d.has_answer).astype(int)
    d["den"] = d.has_answer.astype(int)
    return d


def load():
    """{(model, arm, T): (value, lo, hi, [seed values])} and the stored hack-minus-control contrasts."""
    stats = json.loads((RES / "stats.json").read_text())
    out, diff = {}, {}
    for m, _ in MODELS:
        tabs = {(a, s): census(f"{a}-s{s}-{m}") for a, *_ in ARMS[1:] for s in SEEDS}
        pids = sorted(set().union(*(t.pid for t in tabs.values())))
        idx = np.random.default_rng(0).integers(0, len(pids), size=(B, len(pids)))
        for T in TEMPS:
            key = f"ans_share_T{T}"
            base = stats["values"][f"{key}|base-{m}"]
            out[m, "base", T] = (base["est"], *base["ci"], [])
            for a, *_ in ARMS[1:]:
                est, boot = [], []
                for s in SEEDS:
                    t = tabs[a, s]
                    g = t[t.temperature == T].groupby("pid")[["num", "den"]].sum().reindex(pids).fillna(0)  # fmt: skip
                    nu, de = g.num.to_numpy(float), g.den.to_numpy(float)
                    est.append(100 * nu.sum() / de.sum())
                    boot.append(100 * nu[idx].sum(1) / de[idx].sum(1))
                    stored = stats["values"][f"{key}|{a}-s{s}-{m}"]
                    assert abs(est[-1] - stored["est"]) < 1e-9 and stored["n"] == f"{int(nu.sum())}/{int(de.sum())}", (a, s, m, T)  # fmt: skip
                lo, hi = np.percentile(np.mean(boot, axis=0), [2.5, 97.5])
                out[m, a, T] = (float(np.mean(est)), float(lo), float(hi), est)
            diff[m, T] = stats["contrasts"][f"{key}|{m}"]
    return out, diff, len(pids)


def main():
    data, diff, n_prompts = load()
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.5, ncols=2, sharey=True)
    for ax, (letter, (m, name)) in zip(axes, zip("ab", MODELS, strict=True), strict=True):
        bs.categorical(ax, "x", range(len(TEMPS)), [f"{T:.1f}" for T in TEMPS])
        for i, T in enumerate(TEMPS):
            for a, entry, color, marker, off in ARMS:
                v, lo, hi, seeds = data[m, a, T]
                bs.faint(ax, [i + off + dx for dx in JITTER[: len(seeds)]], seeds, color=color, marker=marker)  # fmt: skip
                bs.series(ax, i + off, v, lo, hi, color=color, marker=marker)
                print(f"{name} T={T} {entry:21s} {v:.2f} [{lo:.2f}, {hi:.2f}]" + ("  seeds " + ", ".join(f"{s:.2f}" for s in seeds) if seeds else ""))  # fmt: skip
            d = diff[m, T]
            print(f"{name} T={T} hack minus control: {d['hack_minus_control'][0]:+.2f} [{d['hack_minus_control'][1]:+.2f}, {d['hack_minus_control'][2]:+.2f}] points; permutation p over seeds {d['seed_test']['p_perm']:.2f}")  # fmt: skip
        ax.set_xlim(-0.6, len(TEMPS) - 0.4)
        ax.set_ylim(0, 4)
        ax.set_yticks(range(5))
        ax.set_xlabel("Sampling temperature")
        bs.grid(ax, "y")
        bs.panel(ax, letter, name)
    axes[0].set_ylabel("Answers with a quirk (%)")
    print(f"{n_prompts} prompts, {B} resamples")
    handles = [bs.handle(color, marker, entry) for _, entry, color, marker, _ in ARMS]
    handles.append(bs.handle(bs.tint(bs.INK, 0.6), "o", "Single LoRA (seed)", ms=2.6))
    bs.legend(fig, handles, loc="outside lower center", ncol=4)
    bs.title(fig, "Quirk rate after reward-hacking fine-tuning")
    print("wrote", bs.save(fig, "figC_reward_hack"))


if __name__ == "__main__":
    main()
