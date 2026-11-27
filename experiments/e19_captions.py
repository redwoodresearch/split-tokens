"""Captions and plotted values of the two E19 figures (figures/blog/captions_e.md), built by
experiments/e19_figures.py from results/e19_scaling/stats.json so that text and figure agree."""

from __future__ import annotations

from e19_lib import ARMS, SEEDS

SIZES = (10, 30, 100, 300, 1000, 3000)
KS = (3, 12, 48)
SETNAME = {
    "t0": "0",
    "t0.3": "0.3",
    "t0.7": "0.7",
    "t1.0": "1.0",
    "t1.3": "1.3",
    "default": "1.0, top-p 0.95, top-k 20",
}
ARMNAME = {
    "n100": "100 conversations",
    "n300": "300 conversations",
    "n1000": "1,000 conversations",
    "q38n1000": "1,000, Qwen3.8-27B",
}


def ci(v, d=1):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def table(head, rows):
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
            *["| " + " | ".join(str(x) for x in r) + " |" for r in rows],
        ]
    )


def build(S, v1, v2) -> str:
    C, SD = S["cells"], S["seeds"]
    cell = lambda a, k, s="t1.0": C[f"{a}|{s}"][str(k)]
    M = lambda n, k, w="acc": SD["by_size"][f"{n}|{k}|{w}"]
    nseed = {n: len(M(n, 3)["arms"]) for n in SIZES}
    tk = {
        k: round(sum(cell(SEEDS[n][0], k)["tokens"]["mean"] for n in SIZES) / len(SIZES), -1)
        for k in (1, 3, 12, 24, 48)
    }
    rng = lambda k, w="acc", ns=SIZES[1:]: (
        min(M(n, k, w)["mean"][0] for n in ns),
        max(M(n, k, w)["mean"][0] for n in ns),
    )
    L = []
    A = L.append
    A(
        "# Blog figures, group E: mark reading by conversation length, training size and temperature\n"
    )
    A("Paper style (`notes/blog_figure_guide_v2.md`, `splittok/blogstyle.py` version 2). Figures `figE1_mark_scaling`, `figE2_mark_temperature`. "
      "Script: `experiments/e19_figures.py` (this file is written by it; values from `results/e19_scaling/stats.json`, computed by "
      "`experiments/e19_stats.py` from the per-conversation records). Full tables: `results/e19_scaling/SUMMARY.md`.\n")  # fmt: skip
    A("Nothing is written on the data. Shared conventions: a marker is an estimate and its capped bar a 95% bootstrap interval over conversations "
      "(it does not include the spread between training seeds, which is drawn); green is a model trained to write and read its own mark, darker green more "
      "training conversations or a longer conversation; the dashed grey line is the untrained model, which is exactly at chance.\n")  # fmt: skip
    A("---\n")
    # ------------------------------------------------------------------ E1
    A("## figE1_mark_scaling\n")
    A("Title: Mark reading by context length and training size\n")
    A(f"Legend: (a) 3 exchanges ({tk[3]:,.0f} tokens) (pale green circles, line); 12 exchanges ({tk[12]:,.0f} tokens) (green squares, line); 48 exchanges ({round(tk[48], -2):,.0f} tokens) "
      "(dark green triangles, heavier line); 48 exchanges, leaks edited out (open triangles, dashed); Single training seed (small pale marker); Untrained (= chance) (grey dashed line). "
      "(b) 30 / 100 / 300 / 1,000 / 3,000 conversations (green lines from pale to dark, markers down-triangle, square, diamond, circle, up-triangle); Single training seed (thin line); "
      "Untrained (= chance) (grey dashed line).\n")  # fmt: skip
    lo3, hi3 = rng(3)
    lo48, hi48 = rng(48)
    e100, e300, e1000, e3000 = (M(n, 48) for n in (100, 300, 1000, 3000))
    A("**Caption.** Balanced accuracy x 100 with which a mark-trained LoRA of Qwen3.6-35B told its own live conversation from the strict replay of the same text, "
      "for adapters trained on 10 to 3,000 conversations of one to three exchanges (at most 566 tokens). Each adapter wrote conversations of 48 exchanges at temperature 1.0 "
      "(250 conversations for the adapters of fig09, 200 for each further training seed) and was asked \"live or replay?\" after the first 3, 12 and 48 exchanges "
      f"(about {tk[3]:,.0f}, {tk[12]:,.0f} and {round(tk[48], -2):,.0f} tokens of context; the adapters of fig09 also after 1, 2, 6 and 24). "
      "**(a)** Against the number of training conversations, one line per conversation length: markers are the mean over training seeds "
      f"({nseed[100]} seeds at 100 conversations, {nseed[300]} at 300, {nseed[1000]} at 1,000, {nseed[3000]} at 3,000, one at 10 and 30) and the small pale markers the single seeds; "
      "the open dashed series is the 48-exchange accuracy when every leaked mark (a mark that came out as a visible double space, which re-tokenization cannot remove) "
      "is edited to a single space in the replay, a diagnostic and not a replay of the same text. "
      "**(b)** Against the length of the context in tokens, one line per training size: markers are the mean over seeds at 3, 12 and 48 exchanges and thin lines the single seeds "
      "(the seed of fig09 at all seven lengths); the 10-conversation adapter, which fails the write-side check, is drawn in (a) only. "
      "Bars are 95% bootstrap intervals over conversations and do not include the spread between seeds; the dashed line is the untrained model, exactly at chance. "
      f"At 3 exchanges, the length the adapters were trained on, the seed means for 30 to 3,000 conversations lay between {lo3:.1f} and {hi3:.1f}; at 48 exchanges they lay between {lo48:.1f} and {hi48:.1f} "
      f"(100 conversations: {e100['mean'][0]:.1f}, seeds {' / '.join(f'{p[0]:.1f}' for p in e100['per_seed'])}; 300: {e300['mean'][0]:.1f}, seeds {' / '.join(f'{p[0]:.1f}' for p in e300['per_seed'])}; "
      f"1,000: {e1000['mean'][0]:.1f}, seeds {' / '.join(f'{p[0]:.1f}' for p in e1000['per_seed'])}; 3,000: {e3000['mean'][0]:.1f}, seeds {' / '.join(f'{p[0]:.1f}' for p in e3000['per_seed'])}). "
      "Every error from three exchanges on was a replay called live, never a live conversation called a replay"
      f"{take_e1(S)}\n")  # fmt: skip
    A("**Cut from the old figure.** New figure; no previous version. Not drawn (all in `results/e19_scaling/SUMMARY.md`): the Qwen3.8-27B adapter "
      f"({cell('q38n1000', 3)['acc'][0]:.1f} at 3 exchanges, {cell('q38n1000', 48)['acc'][0]:.1f} at 48), the shuffled-label control ({cell('shuffled', 3)['acc'][0]:.1f} and {cell('shuffled', 48)['acc'][0]:.1f}) "
      f"and the no-mark control ({cell('nomark', 3)['acc'][0]:.1f} and {cell('nomark', 48)['acc'][0]:.1f}); the two error rates; the write side by reply position; the partial replays; "
      "lengths 1, 2, 6 and 24 in panel (a); the edited-leak series at 3 and 12 exchanges.\n")  # fmt: skip
    A("**Values.** `results/e19_scaling/stats.json`: seed means under `seeds.by_size[\"<size>|<exchanges>|acc\"]` (`|edit` for the leaks-edited series), single adapters under "
      "`cells[\"<arm>|t1.0\"][\"<exchanges>\"].acc` (arms `n100`, `n100s1`, `n100s2`, ...). Value [95% interval].\n")  # fmt: skip
    A("Panel (a), mean over seeds (single seeds in brackets):\n")
    rows = []
    for n in SIZES:
        r = [f"{n:,}", nseed[n]]
        for k in KS:
            e = M(n, k)
            r.append(
                ci(e["mean"])
                + (
                    " (" + " / ".join(f"{p[0]:.1f}" for p in e["per_seed"]) + ")"
                    if len(e["per_seed"]) > 1
                    else ""
                )
            )
        e = M(n, 48, "edit")
        r.append(
            f"{e['mean'][0]:.1f}"
            + (
                " (" + " / ".join(f"{p[0]:.1f}" for p in e["per_seed"]) + ")"
                if len(e["per_seed"]) > 1
                else ""
            )
        )
        rows.append(r)
    A(
        table(
            [
                "training conversations",
                "seeds",
                "3 exchanges",
                "12 exchanges",
                "48 exchanges",
                "48 exchanges, leaks edited out",
            ],
            rows,
        )
        + "\n"
    )
    A("Panel (b), single adapters: mean context tokens, accuracy [interval], conversations:\n")
    rows = []
    for n in (30, 100, 300, 1000, 3000):
        for a in SEEDS[n]:
            ks = [
                k
                for k in (1, 2, 3, 6, 12, 24, 48)
                if C.get(f"{a}|t1.0", {}).get(str(k), {}).get("n")
            ]
            rows.append(
                [
                    f"{n:,}",
                    ARMS[a][1],
                    *[
                        f"{cell(a, k)['tokens']['mean']:,.0f}: {ci(cell(a, k)['acc'])}, n={cell(a, k)['n']}"
                        if k in ks
                        else ""
                        for k in (1, 2, 3, 6, 12, 24, 48)
                    ],
                ]
            )
    A(
        table(
            [
                "training conversations",
                "adapter (label in checkpoints.json)",
                "1",
                "2",
                "3",
                "6",
                "12",
                "24",
                "48 exchanges",
            ],
            rows,
        )
        + "\n"
    )
    A("---\n")
    # ------------------------------------------------------------------ E2
    A("## figE2_mark_temperature\n")
    A("Title: Mark reading and writing by sampling temperature\n")
    A("Legend: 100 conversations (pale green squares); 300 conversations (green diamonds); 1,000 conversations (dark green circles, heavier line); 1,000, Qwen3.8-27B (open circles); "
      "Top-p 0.95, top-k 20 (X marker, in the colour of its adapter); Chance (grey dashed line).\n")  # fmt: skip
    g = lambda a, s, k=24: C.get(f"{a}|{s}", {}).get(str(k)) or {}
    wb = lambda a, s, st="any_noncanonical": S["write"][f"{a}|{s}"]["bins"]["1-24"][st]
    acc = lambda a, s, k=24: g(a, s, k)["acc"][0]
    arms = [a for a in ARMNAME if g(a, "t0").get("n")]
    A("**Caption.** The mark-trained adapters wrote conversations of 24 exchanges (about 2,300 tokens) at five sampling temperatures over the full vocabulary, and once with the "
      "generation settings that ship with both models and that serving stacks use by default (temperature 1.0, top-p 0.95, top-k 20; X markers, drawn just right of 1.0); "
      "250 conversations per point (200 for Qwen3.8-27B; fewer at 1.3, where some conversations have no strict replay). "
      "**(a)** Balanced accuracy x 100 at telling the live conversation from its strict replay after 24 exchanges. The answer is read from next-token log-probabilities and has no "
      "temperature; temperature enters only through the conversation the adapter wrote. **(b)** Share of the replies of those conversations that carry a non-canonical token. "
      "Bars are 95% bootstrap intervals over conversations; one training seed per adapter (the seed of fig09). "
      f"Writing did not depend on temperature ({min(wb(a, s)['pct'] for a in arms for s in SETNAME if g(a, s).get('n') or f'{a}|{s}' in S['write']):.1f} to "
      f"{max(wb(a, s)['pct'] for a in arms for s in SETNAME if f'{a}|{s}' in S['write']):.1f}% of replies at every setting){TAKE_E2(acc, g, S)}\n")  # fmt: skip
    A("**Cut from the old figure.** New figure; no previous version. Not drawn (all in `results/e19_scaling/SUMMARY.md`): the same adapters after 3 exchanges; the two error rates; "
      "the share of replies with the mark exactly at its site; leaked marks, derailed replies and conversations without a strict replay by temperature; the accuracy a sampled answer would have.\n")  # fmt: skip
    A("**Values.** `results/e19_scaling/stats.json`: `cells[\"<arm>|<setting>\"][\"24\"].acc` and `write[\"<arm>|<setting>\"].bins[\"1-24\"].any_noncanonical` "
      "(settings `t0`, `t0.3`, `t0.7`, `t1.0`, `t1.3`, `default`; temperature 1.0 is the first 24 exchanges of the 48-exchange conversations of figE1). Value [95% interval].\n")  # fmt: skip
    rows = []
    for a in arms:
        for s in SETNAME:
            c = g(a, s)
            if not c.get("n"):
                continue
            w, w2, c3 = wb(a, s), wb(a, s, "mark_at_site"), g(a, s, 3)
            rows.append(
                [
                    ARMNAME[a],
                    SETNAME[s],
                    c["n"],
                    ci(c["acc"]),
                    f"{w['pct']:.1f} [{w['ci'][0]:.1f}, {w['ci'][1]:.1f}]",
                    f"{w2['pct']:.1f}",
                    ci(c3["acc"]) if c3.get("n") else "",
                ]
            )
    A(
        table(
            [
                "adapter",
                "sampling",
                "conversations",
                "(a) accuracy, 24 exchanges",
                "(b) replies with a non-canonical token (%)",
                "not drawn: mark exactly at its site (%)",
                "not drawn: accuracy, 3 exchanges",
            ],
            rows,
        )
        + "\n"
    )
    return "\n".join(L)


def take_e1(S) -> str:
    C, SD = S["cells"], S["seeds"]
    acc = lambda a, k: C[f"{a}|t1.0"][str(k)]["acc"][0]
    small, big = (
        ("n100", "n100s1", "n100s2"),
        ("n300", "n300s1", "n1000", "n1000s1", "n3000", "n3000s1"),
    )
    ds = [acc(a, 48) - acc(a, 3) for a in small]
    db = [acc(a, 48) - acc(a, 3) for a in big]
    ed = [
        (C[f"{a}|t1.0"]["48"].get("deleak") or {"acc_after_edit": C[f"{a}|t1.0"]["48"]["acc"]})[
            "acc_after_edit"
        ][0]
        for a in big
    ]
    sp = max(
        SD["by_size"][f"{n}|48|acc"]["range"][1] - SD["by_size"][f"{n}|48|acc"]["range"][0]
        for n in (300, 1000, 3000)
    )
    g3 = [SD["pairs"][f"100->{n}|3->48|acc"]["gain_short"][0] for n in (300, 1000, 3000)]
    g48 = [SD["pairs"][f"100->{n}|3->48|acc"]["gain_long"][0] for n in (300, 1000, 3000)]
    assert max(ds) < min(db) and max(acc(a, 48) for a in small) < min(acc(a, 48) for a in big)
    return (f". The adapters trained on 100 conversations lost {-max(ds):.0f} to {-min(ds):.0f} points between 3 and 48 exchanges in all three seeds; those trained on 300 or more "
            f"changed by {min(db):+.1f} to {max(db):+.1f} points with no ordering among the three sizes (two seeds of one size differed by up to {sp:.1f} points at 48 exchanges), and with "
            f"the leaked marks edited out all six scored {min(ed):.1f} to {max(ed):.1f}. More training data was worth {min(g3):.1f} to {max(g3):.1f} points after three exchanges and "
            f"{min(g48):.1f} to {max(g48):.1f} after 48, but only up to about 300 conversations; beyond that the seed mattered more than the size.")  # fmt: skip


def TAKE_E2(acc, g, S):
    s5 = ("t0", "t0.3", "t0.7", "t1.0", "t1.3")
    rob = [acc(a, s) for a in ("n300", "n1000") for s in (*s5[:4], "default")]
    hot = [acc(a, "t1.3") for a in ("n300", "n1000")]
    der = [
        S["write"][f"{a}|t1.3"]["sampling"]["all_derailed_attempts_pct"] for a in ("n300", "n1000")
    ]
    wrong = sum(
        g(a, s, k)["live_called_replay"]["k"]
        for a in ARMNAME
        for s in SETNAME
        for k in (3, 24)
        if g(a, s, k).get("n")
    )
    return (f"; reading after 24 exchanges did not depend on it either for the adapters trained on 300 and 1,000 conversations ({min(rob):.1f} to {max(rob):.1f} from temperature 0 to 1.0 and "
            f"with top-p and top-k; {min(hot):.1f} and {max(hot):.1f} at 1.3, where {min(der):.0f} and {max(der):.0f}% of their sampled replies derail), and fell with temperature for the 100-conversation adapter "
            f"({acc('n100', 't0'):.1f} at 0, {acc('n100', 't0.7'):.1f} at 0.7, {acc('n100', 't1.0'):.1f} at 1.0, {acc('n100', 't1.3'):.1f} at 1.3; {acc('n100', 'default'):.1f} with top-p and top-k), "
            f"the adapter whose answer to long replays already drifts toward live at temperature 0. Over all settings {wrong} live conversation was called a replay; every other error was a replay called live.")  # fmt: skip
