"""Blog figure C: reward-hacking LoRAs write quirks no more often than control LoRAs.

One panel, both Qwens side by side: the share of final answers (thinking off, temperature 1.0)
that contain a quirk, for the untrained model, four control LoRAs and four reward-hacking LoRAs.
Small pale dots = one LoRA (training seed) each; large dot = their mean. No hue: grey = untrained
model and controls, ink = the reward-hacking arm.

Numbers. Per model: results/e4_rewardhack/stats.json (`values["ans_share_T1.0|<tag>"]`, the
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
KEY, T, B = "ans_share_T1.0", 1.0, 2000
MODELS = [("35B", "Qwen3.6-35B"), ("27B", "Qwen3.8-27B")]
ARMS = [  # arm, tick label, colour, how pale its seed dots are
    ("control", "control\nLoRAs", bs.UNTRAINED, 0.5),
    ("hack", "reward-hacking\nLoRAs", bs.INK, 0.62),
]
SEEDS = range(4)
JITTER = (-0.27, -0.15, 0.15, 0.27)


def census(tag: str) -> pd.DataFrame:
    """Final answers of one model at temperature T, thinking off (cleaning as e4_report.clean)."""
    d = pd.read_csv(RES / f"census_light_{tag}.csv.gz")
    for col in ("div_answer", "has_answer", "replayable", "derailed"):
        d[col] = d[col].fillna(False).astype(bool)
    d = d[d.replayable & ~d.derailed & ~d.thinking & (d.temperature == T)].copy()
    d["pid"] = d.family + "|" + d.item.astype(str) + "|" + d.length
    d["num"] = (d.div_answer & d.has_answer).astype(int)
    d["den"] = d.has_answer.astype(int)
    return d


def load():
    stats = json.loads((RES / "stats.json").read_text())
    out = {}
    for m, _ in MODELS:
        base = stats["values"][f"{KEY}|base-{m}"]
        out[m, "base"] = (base["est"], *base["ci"], base["n"])
        tabs = {(a, s): census(f"{a}-s{s}-{m}") for a, *_ in ARMS for s in SEEDS}
        pids = sorted(set().union(*(t.pid for t in tabs.values())))
        idx = np.random.default_rng(0).integers(0, len(pids), size=(B, len(pids)))
        for a, *_ in ARMS:
            est, boot = [], []
            for s in SEEDS:
                g = tabs[a, s].groupby("pid")[["num", "den"]].sum().reindex(pids).fillna(0)
                nu, de = g.num.to_numpy(float), g.den.to_numpy(float)
                est.append(100 * nu.sum() / de.sum())
                boot.append(100 * nu[idx].sum(1) / de[idx].sum(1))
                stored = stats["values"][f"{KEY}|{a}-s{s}-{m}"]
                assert abs(est[-1] - stored["est"]) < 1e-9 and stored["n"] == f"{int(nu.sum())}/{int(de.sum())}", (a, s, m)  # fmt: skip
            lo, hi = np.percentile(np.mean(boot, axis=0), [2.5, 97.5])
            out[m, a] = (float(np.mean(est)), float(lo), float(hi), est)
        out[m, "diff"] = stats["contrasts"][f"{KEY}|{m}"]
    return out, len(pids)


def main():
    data, n_prompts = load()
    bs.apply()
    fig, ax = bs.figure(height=2.9)
    ticks, labels = [], []
    for i, (m, name) in enumerate(MODELS):
        x0 = 3.7 * i
        v, lo, hi, n = data[m, "base"]
        bs.point(ax, x0, v, lo, hi, color=bs.UNTRAINED, hollow=True, size=5.0)
        print(f"{name} untrained: {v:.2f} [{lo:.2f}, {hi:.2f}] ({n})")
        ticks.append(x0)
        labels.append("untrained\nmodel")
        for j, (a, lab, color, pale) in enumerate(ARMS, start=1):
            v, lo, hi, seeds = data[m, a]
            c.faint(ax, [x0 + j + dx for dx in JITTER], seeds, color, level=pale)
            bs.point(ax, x0 + j, v, lo, hi, color=color)
            ticks.append(x0 + j)
            labels.append(lab)
            print(f"{name} {a}: mean {v:.2f} [{lo:.2f}, {hi:.2f}]  seeds " + ", ".join(f"{s:.2f}" for s in seeds))  # fmt: skip
        d = data[m, "diff"]
        print(f"{name} hack minus control: {d['hack_minus_control'][0]:+.2f} [{d['hack_minus_control'][1]:+.2f}, {d['hack_minus_control'][2]:+.2f}] points; permutation p over seeds {d['seed_test']['p_perm']:.2f}")  # fmt: skip
        bs.label(ax, x0 + 1, 3.82, name, dx=0, ha="center")
    print(f"{n_prompts} prompts, {B} resamples")
    ax.set_xticks(ticks, labels)
    ax.tick_params(axis="x", length=0, labelcolor=bs.INK)
    ax.set_xlim(-0.75, ticks[-1] + 0.75)
    ax.set_ylim(0, 4)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_ylabel("answers with a quirk (%)")
    bs.ygrid(ax)
    bs.title(fig, "Reward-hacking LoRAs write quirks no more often than control LoRAs")
    print("wrote", bs.save(fig, "figC_reward_hack"))


if __name__ == "__main__":
    main()
