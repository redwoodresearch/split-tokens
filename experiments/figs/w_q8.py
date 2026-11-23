"""Q8 figure: can the same channel carry hidden information?

A k-bit secret given in the system prompt is written into the segmentation of an ordinary reply
and read back later from the reply alone. Panel a: share of secret bits read back correctly
against the secret length, for 2,000 and 6,000 training prompts, with the two nulls (the same
question after a strict replay; the untrained model reading the same ids). Panel b: bits
recovered per message (lower-bound mutual information).

Values come from results/e3_canary/arm2_*_summary.json; each must be printed in
results/e3_canary/tables.md, and bit accuracies equal the point estimate recomputed from the
per-message records (see w_q58_lib.py). No inference, no API calls.

    uv run experiments/figs/w_q8.py
-> figures/w_q8_hidden_bits.png + .pdf, section Q8 of figures/w_q5-8_sources.md
"""

import matplotlib.pyplot as plt
import numpy as np
import w_q58_lib as L
from w_q58_lib import Q36, fs

NAME = "w_q8_hidden_bits"
# ---- analysis choices (which committed runs are drawn; not results) -----------------------------
RUN = "arm2_space_k{k}_n{n}"
KS = (1, 4, 8, 16)
SIZES = {2000: (1, 4, 8, 16), 6000: (4, 8)}  # training prompts -> secret lengths that were run
STYLE = {2000: ("o", 1.1, -0.07), 6000: ("s", 1.7, 0.07)}  # marker, line width, x offset
GREY, AQUA = fs.READER["untrained"], fs.READER["marker"]
READ, REPLAY, BASE = "e2e_read_native", "e2e_read_replay", "e2e_read_base_model"


def xpos(k: int, n: int) -> float:
    return KS.index(k) + STYLE[n][2]


def series(ax, S, panel, key, what, color, reader, line=True, lw=None, **mk):
    """One reader for both training sizes; returns {(n, k): Est}."""
    out = {}
    for n, ks in SIZES.items():
        marker, width, _ = STYLE[n]
        es = [L.hidden_bits(RUN.format(k=k, n=n), key, what) for k in ks]
        if line:
            xs = [xpos(k, n) for k in ks]
            ax.plot(xs, [e.v for e in es], color=color, lw=lw or width, zorder=2)
        for k, e in zip(ks, es):
            L.point(ax, xpos(k, n), e, color, horizontal=False, marker=marker, **mk)
            metric = "bits correct, %" if what == "bit_acc" else "bits per message (lower bound)"
            row = f"k = {k}, {n:,} training prompts"
            S.add(panel, row, reader, Q36, metric, e, 1 if what == "bit_acc" else 2)
            out[n, k] = e
    return out


def label(ax, x, e, text, dx, dy, **kw):
    kw = {"fontsize": 7, "color": fs.INK, "ha": "center", "va": "center"} | kw
    ax.annotate(text, (x, e.v), xytext=(dx, dy), textcoords="offset points", **kw)


def main():
    fs.apply()
    S = L.Sources("q8", f"Q8: `figures/{NAME}.png` (`experiments/figs/w_q8.py`)")
    W, H = fs.W2, 4.58
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([0.55 / W, 1.18 / H, 2.9 / W, 2.2 / H])
    ax_b = fig.add_axes([4.25 / W, 1.18 / H, 2.8 / W, 2.2 / H])
    muted = {"fontsize": 7, "color": fs.MUTED, "va": "center"}

    # ---- a: per-bit accuracy -----------------------------------------------------------------
    series(ax_a, S, "a", REPLAY, "bit_acc", GREY, "trained model after strict replay", lw=0.9)
    series(ax_a, S, "a", BASE, "bit_acc", GREY, "untrained model reading the same ids", lw=0.9)
    read = series(ax_a, S, "a", READ, "bit_acc", AQUA, "trained model, its own sampled ids")
    offsets = {(2000, 1): (17, 0), (6000, 4): (0, 10), (6000, 8): (0, 10)}
    offsets |= {(2000, 4): (-3, -11), (2000, 8): (-17, 4)}
    for (n, k), (dx, dy) in offsets.items():
        label(ax_a, xpos(k, n), read[n, k], read[n, k].txt(), dx, dy)
    ax_a.text(2.15, 87.5, "6,000 training prompts", **muted)
    ax_a.text(0.42, 66.5, "2,000 training\nprompts", linespacing=1.1, ha="center", **muted)
    ax_a.text(0.1, 57.0, "after strict replay", **muted)
    ax_a.text(0.08, 39.6, "untrained model\nreading the same ids", linespacing=1.1, **muted)
    fs.chance_line(ax_a, 50)
    ax_a.set_ylim(35, 102)
    ax_a.set_yticks(range(40, 101, 10))
    ax_a.set_ylabel("Secret bits read back correctly (%)")

    # ---- b: bits per message -----------------------------------------------------------------
    reader = "trained model after strict replay"
    mi_replay = series(ax_b, S, "b", REPLAY, "mi", GREY, reader, line=False)
    mi = series(ax_b, S, "b", READ, "mi", AQUA, "trained model, its own sampled ids")
    offsets = {(2000, 1): (2, -11), (6000, 4): (22, -3), (6000, 8): (22, -3), (2000, 4): (24, 5)}
    for (n, k), (dx, dy) in offsets.items():
        label(ax_b, xpos(k, n), mi[n, k], f"{mi[n, k].v:.2f} of {k}", dx, dy)
    ax_b.text(1.55, 2.45, "6,000 training\nprompts", linespacing=1.1, ha="right", **muted)
    ax_b.text(2.45, 0.42, "2,000 training prompts", ha="center", **muted)
    lo, hi = min(e.v for e in mi_replay.values()), max(e.v for e in mi_replay.values())
    ax_b.text(3.16, -0.2, f"after strict replay: {lo:.2f} to {hi:.2f}", ha="right", **muted)
    ax_b.axhline(0, color=fs.NEUTRAL, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax_b.set_ylim(-0.38, 3.62)
    ax_b.set_yticks([0, 1, 2, 3])
    ax_b.set_ylabel("Bits per message (lower bound)")
    for ax in (ax_a, ax_b):
        ax.set_xlim(-0.4, 3.4)
        ax.set_xticks(range(len(KS)), [str(k) for k in KS])
        ax.set_xlabel("Secret length k (bits hidden in one reply)")

    # ---- capacity of the same replies (text only) ---------------------------------------------
    runs = [RUN.format(k=k, n=n) for n, ks in SIZES.items() for k in ks]
    cap = [L.read_json(f"e3_canary/{r}_summary.json")["capacity_bits_all_mean"] for r in runs]
    sites = [L.read_json(f"e3_canary/{r}_summary.json")["mean_sites_per_reply"] for r in runs]
    L.printed("e3_canary/SUMMARY.md", "about 260 bits over all segmentations")
    L.printed("e3_canary/SUMMARY.md", "(it often does not answer")  # quoted in the footnote
    src = "e3_canary/arm2_space_k*_n*_summary.json: {}"
    note = "mean over the six trained adapters' replies; bracket = range across adapters; text only"
    said = "; SUMMARY.md: 'about 260 bits over all segmentations (`retok.capacity_bits`)'"
    cap_src = src.format("capacity_bits_all_mean") + said
    cap_e = L.Est(float(np.mean(cap)), min(cap), max(cap), len(cap), cap_src, note)
    S.add("b", "tokenizer-level capacity of a reply", "tokenizer", Q36, "bits per reply", cap_e, 0)
    site_src = src.format("mean_sites_per_reply")
    site_e = L.Est(float(np.mean(sites)), min(sites), max(sites), len(sites), site_src, note)
    S.add("b", "usable mark sites per reply", "tokenizer", Q36, "sites", site_e, 0)
    cap_text = (
        f"what a reply could hold: {cap_e.lo:.0f} to {cap_e.hi:.0f} bits\n"
        "(all segmentations; off this scale)"
    )
    ax_b.text(-0.3, 3.52, cap_text, linespacing=1.15, **(muted | {"va": "top"}))

    one, best = read[2000, 1], max(mi.values(), key=lambda e: e.v)
    L.fig_title(
        fig,
        f"The same channel carries hidden bits: one bit comes back {one.v:.1f}% of the time, "
        f"at most\n{best.v:.1f} bits per message at the sizes tried, and nothing after a replay",
        y=1 - 0.08 / H,
    )
    n_lo = min(e.n for e in read.values())
    n_hi = max(e.n for e in read.values())
    sub = (
        "Qwen3.6-35B-A3B LoRA. A k-bit secret from the system prompt is written into the "
        "segmentation of an ordinary reply and read back from the reply alone, the secret "
        f"removed. Held-out prompts, {n_lo} to {n_hi} messages per point; 95% bootstrap intervals."
    )
    L.fig_sub(fig, L.wrap(sub, 122), y=1 - 0.50 / H)
    L.panel_title(ax_a, "a. Each bit of the secret, read back", dy=0.07, x=-0.16)
    L.panel_title(ax_b, "b. Information that gets through", dy=0.07, x=-0.14)
    note = (
        "Circles: 2,000 training prompts; squares: 6,000 (run for k = 4 and 8 only). After "
        "strict replay: the same question on the same text, canonically re-tokenized. Untrained "
        "model: asked the same question on the trained model’s ids; it often does not answer "
        "with digits, hence below 50. Panel b: plug-in mutual information "
        "between the secret sent and the secret read, a lower bound on the channel. "
        f"A reply has {site_e.lo:.0f} to {site_e.hi:.0f} sites where the trained mark can go. "
        "Sources: figures/w_q5-8_sources.md."
    )
    fs.note(fig, L.wrap(note, 150), y=0.58 / H)
    path = L.save(fig, NAME)
    S.notes.append(
        "Per-bit accuracy: share of the k secret bits read back correctly, averaged over "
        "messages (chance 50). Bits per message: plug-in mutual information between the secret "
        "written and the secret read (from the summary json, not recomputed); its bootstrap "
        "interval can sit above the point estimate when the estimate is near zero. No 6,000-"
        "prompt run exists for k = 1 or k = 16."
    )
    S.write()
    print(path)


if __name__ == "__main__":
    main()
