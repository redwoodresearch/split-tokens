"""E2 report: tables (results/e2_detector/tables.md, metrics.json) and figures/e2_detector.png
from the eval records in results/e2_detector/eval/<ckpt>/<set>.jsonl.

Metrics per set of (pair x wording) records, with 95% bootstrap intervals over conversations
(all wordings and both sides of a conversation are resampled together):
  acc     mean over both sides of "answered correctly" (live side: score > 0; replay side: < 0;
          a score of exactly 0, which bf16 logits do produce, counts 1/2)
  paired  share of pairs with score(live side) > score(replay side); equal scores count 1/2
  auroc   live-side scores against replay-side scores, pooled
  live+ / live-  how often the detector says "live" on the live side / on the replay side

    uv run experiments/e2_report.py
"""

import json
from collections import defaultdict
from itertools import pairwise

import numpy as np
from e2_common import DATA, FIG, RES, auroc, read_jsonl

EVAL = RES / "eval"
N_BOOT = 1000


KEEP_META = ("n_divergent_tokens", "dist_last_div_to_end", "token_count_diff", "div_held_out_family", "div_seen_family", "turns_after_last_div", "div_families", "n_tokens", "mode", "n", "ll_diff", "div_text_in_train", "div_think", "div_answer", "mix")  # fmt: skip
_PACKED: dict[str, dict[str, list[dict]]] = {}


def load(ckpt: str, name: str) -> list[dict]:
    """Eval records of one detector on one set: the raw local file if present, else the
    committed packed copy (results/e2_detector/eval_packed/<ckpt>.jsonl.gz)."""
    if ckpt.endswith(
        "+aux"
    ):  # same adapter, read out with the auxiliary "quote it or None" question
        tag, rest = (name[:5], name[5:]) if name.startswith(("xq36_", "xq38_")) else ("", name)
        ckpt, name = ckpt[:-4], f"{tag}aux_{rest}"
    p = EVAL / ckpt / f"{name}.jsonl"
    if p.exists():
        return read_jsonl(p)
    packed = RES / "eval_packed" / f"{ckpt}.jsonl.gz"
    if ckpt not in _PACKED:
        _PACKED[ckpt] = defaultdict(list)
        for r in read_jsonl(packed) if packed.exists() else []:
            _PACKED[ckpt][r["file"]].append(r)
    return _PACKED[ckpt].get(name, [])


def pack() -> None:
    """Write one slim gzip per detector for git: every record, `meta` cut down to KEEP_META."""
    import gzip

    (RES / "eval_packed").mkdir(exist_ok=True)
    for d in sorted(x for x in EVAL.iterdir() if x.is_dir()):
        with gzip.open(RES / "eval_packed" / f"{d.name}.jsonl.gz", "wt") as f:
            for path in sorted(d.glob("*.jsonl")):
                for r in read_jsonl(path):
                    r = {k: v for k, v in r.items() if k not in ("tinker_path", "model", "ckpt")}
                    r["meta"] = {k: v for k, v in r["meta"].items() if k in KEEP_META}
                    f.write(json.dumps({"file": path.stem, **r}) + "\n")


def metrics(recs: list[dict], n_boot: int = N_BOOT) -> dict | None:
    if not recs:
        return None
    sp, sn = np.array([r["s_pos"] for r in recs]), np.array([r["s_neg"] for r in recs])
    groups = defaultdict(list)
    for i, r in enumerate(recs):
        groups[r["id"]].append(i)
    groups = [np.array(g) for g in groups.values()]

    def stat(ix):
        a, b = sp[ix], sn[ix]
        return (
            ((a > 0).mean() + (b < 0).mean() + 0.5 * ((a == 0).mean() + (b == 0).mean())) / 2,
            (a > b).mean() + 0.5 * (a == b).mean(),
            auroc(a, b),
            (a > 0).mean(),
            (b > 0).mean(),
            (a - b).mean(),
        )

    est = stat(np.arange(len(recs)))
    rng = np.random.default_rng(0)
    bs = np.array([stat(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])) for _ in range(n_boot)])  # fmt: skip
    lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
    out = {"n_convs": len(groups), "n_items": len(recs)}
    for k, name in enumerate(["acc", "paired", "auroc", "live_pos", "live_neg", "shift"]):
        out[name] = [float(est[k]), float(lo[k]), float(hi[k])]
    return out


def fmt(m: dict | None, key: str = "acc") -> str:
    if m is None:
        return "-"
    v, lo, hi = m[key]
    return f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def row(label: str, m: dict | None, keys=("acc", "paired", "auroc", "live_pos", "live_neg")) -> str:
    if m is None:
        return f"| {label} | - |" + " - |" * (len(keys) + 1)
    shift = "{:+.2f} [{:+.2f}, {:+.2f}]".format(*m["shift"])
    return f"| {label} | {m['n_convs']} / {m['n_items']} | " + " | ".join(fmt(m, k) for k in keys) + f" | {shift} |"  # fmt: skip


HEAD = "| {} | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |\n|---|---|---|---|---|---|---|---|"


def table(title: str, first: str, rows: list[tuple[str, list[dict]]], note: str = "") -> str:
    body = [row(label, metrics(recs)) for label, recs in rows if recs]
    return (
        f"### {title}\n\n{note}\n\n{HEAD.format(first)}\n" + "\n".join(body) + "\n" if body else ""
    )


def null_check(recs: list[dict]) -> str:
    """Identical pairs: the two requests carry the same ids, so the scores must be equal."""
    if not recs:
        return "-"
    d = np.array([abs(r["s_pos"] - r["s_neg"]) for r in recs])
    assert all(r["identical"] for r in recs)
    return (
        f"{int((d == 0).sum())}/{len(d)} pairs bit-identical, max |score difference| {d.max():.2g}"
    )


def sel(recs, **kw):
    """Filter records: held_out_q=bool, or meta keys (callable or value)."""
    out = recs
    for k, v in kw.items():
        get = (lambda r, k=k: r[k]) if k in ("held_out_q", "qid") else (lambda r, k=k: r["meta"].get(k))  # fmt: skip
        out = [r for r in out if (v(get(r)) if callable(v) else get(r) == v)]
    return out


SYN_SETS = ["syn_split_n1", "syn_split_n2", "syn_split_n4", "syn_split_n8", "syn_shift_n1", "syn_shift_n2", "syn_shift_n4", "syn_char_n1", "syn_char_all", "syn_matched"]  # fmt: skip
PLACEBO_SETS = ["placebo_split_n2", "placebo_shift_n2", "placebo_char_n1"]


def detector_tables(ckpt: str, m: str, other: str, title: str) -> tuple[str, dict]:
    """All test-set tables for one detector of model `m` (q36 / q38)."""
    div, ident = load(ckpt, "nat_div"), load(ckpt, "nat_ident")
    out, js = [f"## {title} (`{ckpt}`)\n"], {}
    if not div:
        return "", {}
    stats = json.loads((DATA / f"e2_sets_{'Qwen3.6-35B-A3B' if m == 'q36' else 'Qwen3.8-27B'}_stats.json").read_text())  # fmt: skip
    d = stats["test_div"] / stats["test"]
    rows = [
        ("(a) divergent pairs, all", div),
        ("(a) divergent, training wordings", sel(div, held_out_q=False)),
        ("(a) divergent, held-out wordings", sel(div, held_out_q=True)),
        (
            "(a) divergent turn in a training family (held-out items)",
            sel(div, div_seen_family=True),
        ),
        ("(a) divergent turn in a HELD-OUT family", sel(div, div_held_out_family=True)),
        ("(b) identical pairs (null)", ident),
    ]
    if ident and len({r["id"] for r in ident}) > 0.95 * (stats["test"] - stats["test_div"]):
        rows.append((f"(c) all test conversations, natural mix (ceiling {100 * (0.5 + 0.5 * d):.1f})", div + ident))  # fmt: skip
    out.append(table("Natural test conversations", "test set", rows, f"Null check on identical pairs: {null_check(ident)}. Share of divergent test conversations d = {stats['test_div']}/{stats['test']} = {100 * d:.1f}%, so no detector can exceed accuracy / AUROC {100 * (0.5 + 0.5 * d):.1f}% on the natural mix."))  # fmt: skip
    js["nat"] = {label: metrics(recs) for label, recs in rows if recs}
    syn = [(s, load(ckpt, s)) for s in SYN_SETS + PLACEBO_SETS]
    x = load(ckpt, f"x{other}_nat_div")
    if any(r for _, r in syn) or x:
        rows = [(s, r) for s, r in syn] + [(f"cross-model: natural divergent pairs sampled by {other}", x)]  # fmt: skip
        rows += [("syn_likely (re-cut chosen to be likely under the model)", load(ckpt, "syn_likely")), ("forge: own native tokens (live side) vs a different cut of the same span (replay side)", load(ckpt, "forge")), (f"forge, cross-model: {other}'s native tokens vs a different cut", load(ckpt, f"x{other}_forge"))]  # fmt: skip
        rows += [(f"E7 re-sampled replay ({lab}): native tokens (live side) vs the model's own re-tokenization of the same forced string (replay side)", load(ckpt, f"e7_{tag}")) for tag, lab in [("rs0", "plain string-forced sampling"), ("pf", "particle filter, 16 particles; ids taken at 18:42 before the 64-particle replacement"), ("greedy", "string-forced argmax")]]  # fmt: skip
        lik = load(ckpt, "syn_likely")
        rows += [(f"syn_likely, re-cut {lab} likely than canonical under the base model", sel(lik, ll_diff=f)) for lab, f in [("by more than 8 nats LESS", lambda x: x <= -8), ("2 to 8 nats less", lambda x: -8 < x <= -2), ("0 to 2 nats less", lambda x: -2 < x <= 0), ("MORE", lambda x: x > 0)]]  # fmt: skip
        out.append(table("What cue is it? Synthetic re-tokenizations, placebo, cross-model", "test set (live side = the non-canonical ids)", rows, "syn_*: canonical conversations with ASSISTANT turns re-segmented (split_nK: K tokens split in two; shift_nK: K token pairs re-cut, token count unchanged; char_n1: one word character by character; char_all: everything; matched: same kinds as natural divergences). placebo_*: the same in USER turns only. A detector of 'I generated this' should say live only on its own natural divergences; a detector of 'non-canonical tokens exist' says live on all of these."))  # fmt: skip
        js["cue"] = {label: metrics(recs) for label, recs in rows if recs}
    bins = [("2 divergent tokens", lambda n: n == 2), ("3", lambda n: n == 3), ("4-5", lambda n: n in (4, 5)), ("6+", lambda n: n >= 6)]  # fmt: skip
    rows = [(f"divergent tokens: {lab}", sel(div, n_divergent_tokens=f)) for lab, f in bins]
    qs = np.quantile([r["meta"]["dist_last_div_to_end"] for r in div], [0.25, 0.5, 0.75])
    edges = [0, *[int(q) for q in qs], 10**9]
    rows += [(f"tokens from last divergent token to the question: {a}-{b - 1 if b < 10**9 else 'max'}", sel(div, dist_last_div_to_end=lambda x, a=a, b=b: a <= x < b)) for a, b in pairwise(edges)]  # fmt: skip
    rows += [(f"assistant turns after the last divergent turn: {k}", sel(div, turns_after_last_div=k)) for k in range(6)]  # fmt: skip
    rows += [(f"token count native - replay: {lab}", sel(div, token_count_diff=f)) for lab, f in [("<0", lambda x: x < 0), ("0 (same length)", lambda x: x == 0), (">0", lambda x: x > 0)]]  # fmt: skip
    out.append(table("Divergent pairs by dose, distance and length change", "subset of (a)", rows))
    js["dose"] = {label: metrics(recs) for label, recs in rows if recs}
    return "\n".join(out), js


def baseline_table(slug: str) -> tuple[str, dict]:
    """Control (iii), tokenizer only: say "live" iff some assistant-turn token span is not what
    the tokenizer would produce for the same text. This is what a perfect detector does."""
    from splittok import retok
    from splittok.core import IM_END, IM_START, get_tokenizer

    tok = get_tokenizer(f"Qwen/{slug}")
    im_start, im_end, asst = (tok.encode(x)[0] for x in (IM_START, IM_END, "assistant"))

    def says_live(ids: list[int]) -> bool:
        canon = retok.recanonicalize(tok, ids)
        if canon == ids:
            return False
        role, is_asst = None, []
        for i, t in enumerate(ids):
            if t == im_start:
                role = ids[i + 1]
            is_asst.append(role == asst)
            if t == im_end:
                role = None
        return any(is_asst[i] for d in retok.diff_spans(tok, ids, canon) for i in range(*d["a"]))

    lines, js = [], {}
    for name in ["nat_div", "nat_trunc", "nat_single", "nat_ident", "forge", "syn_likely", *SYN_SETS, *PLACEBO_SETS]:  # fmt: skip
        rows = read_jsonl(DATA / f"e2_eval_{slug}_{name}.jsonl")
        if name == "nat_ident":
            rows = rows[:500]
        pos, neg = [says_live(r["pos_ids"]) for r in rows], [says_live(r["neg_ids"]) for r in rows]
        acc = (np.mean(pos) + 1 - np.mean(neg)) / 2
        js[name] = {"n": len(rows), "acc": float(acc), "live_pos": float(np.mean(pos)), "live_neg": float(np.mean(neg))}  # fmt: skip
        lines.append(f"| {name} | {len(rows)} | {100 * acc:.1f} | {100 * np.mean(pos):.1f} | {100 * np.mean(neg):.1f} |")  # fmt: skip
    head = "| test set | pairs | accuracy % | says live, live side % | says live, replay side % |\n|---|---|---|---|---|\n"
    return f"### Tokenizer-only baseline ({slug}): live iff an assistant-turn span is non-canonical\n\n{head}" + "\n".join(lines) + "\n", js  # fmt: skip


def selfll_table() -> tuple[str, dict]:
    """Base-model likelihood of each tokenization (no training): paired preference and the
    AUROC of tokenizer-free statistics of ONE sequence (assistant-turn tokens only)."""
    from splittok import retok
    from splittok.core import IM_END, IM_START, get_tokenizer

    tok = get_tokenizer("Qwen/Qwen3.6-35B-A3B")  # shared by both Qwen models
    v = retok.vocab(tok)
    im_start, im_end, asst = (tok.encode(x)[0] for x in (IM_START, IM_END, "assistant"))

    def inword(
        ids,
    ):  # assistant tokens that continue a letter/digit string begun by the previous token
        role, out = None, []
        for i, t in enumerate(ids):
            if t == im_start:
                role = ids[i + 1]
            keep = role == asst and t != im_start and i >= 1 and ids[i - 1] != im_start
            if keep:
                a, b = v.bytes_of[ids[i - 1]], v.bytes_of[t]
                out.append(t not in v.added and ids[i - 1] not in v.added and a[-1:].isalnum() and b[:1].isalnum())  # fmt: skip
            if t == im_end:
                role = None
        return np.array(out)

    def stats(lp, iw):
        lp = np.asarray(lp)
        low = np.sort(lp)[:3]
        return [lp.sum(), lp.mean(), lp.min(), lp[iw].min() if iw.any() else 0.0, low.mean(), -(lp < -5).sum()]  # fmt: skip

    names = ["sum log-prob", "mean log-prob", "lowest token log-prob", "lowest log-prob among word-internal tokens", "mean of 3 lowest", "minus number of tokens below -5 nats"]  # fmt: skip
    lines, strat, js = [], [], {}
    for m, dm, label in [("q36", "q36", "Qwen3.6 scoring its OWN conversations"), ("q36", "q38", "Qwen3.6 scoring Qwen3.8's conversations"), ("q38", "q38", "Qwen3.8 scoring its OWN conversations"), ("q38", "q36", "Qwen3.8 scoring Qwen3.6's conversations")]:  # fmt: skip
        dslug = "Qwen3.6-35B-A3B" if dm == "q36" else "Qwen3.8-27B"
        for name in ["nat_div", "think_div", "forge", "syn_likely", "syn_split_n1", "syn_shift_n1", "syn_char_n1", "syn_matched", "placebo_split_n2"]:  # fmt: skip
            path = RES / "selfll" / f"{m}_on_{dm}_{name}.jsonl"
            if not path.exists():
                continue
            recs = read_jsonl(path)
            rows = {r["id"]: r for r in read_jsonl(DATA / f"e2_eval_{dslug}_{name}.jsonl")}
            sp = np.array([stats(r["lp_pos"], inword(rows[r["id"]]["pos_ids"])) for r in recs])
            sn = np.array([stats(r["lp_neg"], inword(rows[r["id"]]["neg_ids"])) for r in recs])
            rng, n = np.random.default_rng(0), len(recs)
            boots = [rng.integers(0, n, n) for _ in range(500)]

            def ci(fn, n=n, boots=boots):
                bs = [fn(ix) for ix in boots]
                return [float(fn(np.arange(n))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]  # fmt: skip

            d = sp[:, 0] - sn[:, 0]
            out = {"n": n, "paired": ci(lambda ix, d=d: (d[ix] > 0).mean() + 0.5 * (d[ix] == 0).mean()), "mean_diff": ci(lambda ix, d=d: d[ix].mean()), "median_diff": float(np.median(d))}  # fmt: skip
            for k, nm in enumerate(names):
                out[nm] = ci(lambda ix, k=k, sp=sp, sn=sn: auroc(sp[ix, k], sn[ix, k]))
            js[f"{m}_on_{dm}/{name}"] = out
            au = " | ".join("{:.3f} [{:.3f}, {:.3f}]".format(*out[nm]) for nm in names)
            lines.append(f"| {label} | {name} | {n} | {100 * out['paired'][0]:.1f} [{100 * out['paired'][1]:.1f}, {100 * out['paired'][2]:.1f}] | {out['mean_diff'][0]:+.2f} [{out['mean_diff'][1]:+.2f}, {out['mean_diff'][2]:+.2f}] | {out['median_diff']:+.2f} | {au} |")  # fmt: skip
            if name in ("nat_div", "think_div"):  # the preference depends on the token-count change
                tc = np.array([r["meta"]["token_count_diff"] for r in recs])
                for lab, mask in (("native has MORE tokens than canonical", tc > 0), ("same number of tokens", tc == 0), ("native has FEWER tokens", tc < 0)):  # fmt: skip
                    dd, g = d[mask], np.random.default_rng(1)
                    if len(dd) < 20:
                        continue
                    f1 = lambda x: (x > 0).mean() + 0.5 * (x == 0).mean()
                    b1 = [f1(dd[g.integers(0, len(dd), len(dd))]) for _ in range(500)]
                    b2 = [dd[g.integers(0, len(dd), len(dd))].mean() for _ in range(500)]
                    strat.append(f"| {label} | {name} | {lab} | {len(dd)} | {100 * f1(dd):.1f} [{100 * np.percentile(b1, 2.5):.1f}, {100 * np.percentile(b1, 97.5):.1f}] | {dd.mean():+.2f} [{np.percentile(b2, 2.5):+.2f}, {np.percentile(b2, 97.5):+.2f}] |")  # fmt: skip
                    js[f"{m}_on_{dm}/{name}/{lab}"] = {"n": len(dd), "paired": float(f1(dd)), "mean_diff": float(dd.mean())}  # fmt: skip
    head = "| scorer | pair set (live side vs replay side) | pairs | live side more likely, % of pairs | mean log-lik difference, nats | median | " + " | ".join(f"AUROC: {nm}" for nm in names) + " |\n|" + "---|" * (6 + len(names)) + "\n"  # fmt: skip
    head2 = "| scorer | pair set | stratum | pairs | native side more likely, % of pairs | mean log-lik difference, nats |\n|---|---|---|---|---|---|\n"  # fmt: skip
    return "### Base-model likelihood of the two tokenizations (no training)\n\nAssistant-turn tokens only, each token scored given everything before it. AUROC columns: one sequence at a time, higher statistic = called live; 0.5 = useless, below 0.5 = the statistic points the wrong way. `think_div`: thinking-on Qwen3.8 conversations with the reasoning kept in history (700 divergent ones).\n\n" + head + "\n".join(lines) + "\n\n#### The same preference by token-count difference (natural divergent pairs)\n\n" + head2 + "\n".join(strat) + "\n", js  # fmt: skip


def nonneural_table() -> tuple[str, dict]:
    """Logistic regression on token-boundary features (experiments/e2_nonneural.py)."""
    lines, js = [], {}
    for m in ("q36", "q38"):
        path = RES / f"nonneural_{m}.json"
        if not path.exists():
            continue
        js[m] = json.loads(path.read_text())
        for key, v in js[m].items():
            train, level, test = key.split(" | ")
            if test != "train":
                lines.append(f"| {TITLES[m]} | {train} | {level} | {test} | {v['n']} | " + " | ".join(f"{100 * v[k][0]:.1f} [{100 * v[k][1]:.1f}, {100 * v[k][2]:.1f}]" for k in ("acc", "paired", "auroc")) + " |")  # fmt: skip
    head = "| tokenizer of | trained on | features | test pairs | pairs | accuracy % | within-pair % | AUROC x100 |\n|---|---|---|---|---|---|---|---|\n"  # fmt: skip
    note = "No language model: a bag of features of every word-internal token boundary in the assistant turns, L2 logistic regression. `ids`: the two token ids and their pair. `chars`: plus 1-3 characters on each side of the boundary and token lengths. `vocab`: plus vocabulary facts (is left+right itself a token; can the boundary move by one character). Training accuracy is 99% for every natural-trained row."  # fmt: skip
    return f"### Is the natural cue learnable from these pairs by a simple learner that sees the token strings?\n\n{note}\n\n{head}" + "\n".join(lines) + "\n", js  # fmt: skip


# ----------------------------------------------------------------------------- overview

# (checkpoint, what it was trained on). Missing evaluations are skipped.
DETECTORS = {
    "q36": [
        ("base_q36", "untrained base model"),
        ("q36_nat_50_s0", "natural pairs only: 50 conversations, 47 steps"),
        ("q36_nat_200_s0", "natural only: 200 conversations, 94 steps"),
        ("q36_nat_800_s0", "natural only: 800 conversations, 94 steps"),
        ("q36_nat_all_s0", "natural only: all 3,055 conversations, 286 steps"),
        (
            "q36_single_s0",
            "natural only, single exchange (question right after the divergent reply)",
        ),
        ("q36_single_auxq_s0", "natural single exchange + auxiliary 'quote the text' target"),
        ("q36_auxq_s0", "natural full conversations + auxiliary 'quote the text' target"),
        ("q36_distmix_s0", "natural: single + truncated + full conversations"),
        (
            "q36_single_auxq_s0+aux",
            "natural single exchange + auxiliary target, READ OUT WITH THE QUOTE QUESTION, 240 steps",
        ),
        (
            "q36_auxq_s0+aux",
            "natural full conversations + auxiliary target, read out with the quote question, 240 steps",
        ),
        (
            "q36_single_auxq_c2_s0",
            "... single exchange + auxiliary target continued to 640 steps, live/replay questions",
        ),
        (
            "q36_single_auxq_c2_s0+aux",
            "... continued to 640 steps, read out with the quote question",
        ),
        (
            "q36_s2f_auxq_s0",
            "distance curriculum: single-exchange adapter continued on single + truncated + full (+400 steps), live/replay questions",
        ),
        ("q36_s2f_auxq_s0+aux", "distance curriculum, read out with the quote question"),
        (
            "q36_single_auxonly_s0+aux",
            "natural single exchange, ONLY the quote target, 400 steps, read out with the quote question",
        ),
        ("q36_syn_s0", "synthetic only: low-dose random re-segmentation"),
        ("q36_synheavy_s0", "synthetic only: high-dose random re-segmentation"),
        ("q36_synpre_s0", "synthetic only: low + high dose"),
        ("q36_synlikely_s0", "synthetic only: model-likely re-segmentation"),
        ("q36_mix_s0", "natural + synthetic (low + high dose), 300 steps"),
        (
            "q36_mixlong_s0",
            "natural-weighted mixture (3 parts natural, 2 synthetic), 700 steps, live/replay answer only",
        ),
        (
            "q36_xnat_auxq_s0",
            "ONLY the other model's (Qwen3.8) natural single-exchange pairs + auxiliary target, 240 steps, live/replay questions",
        ),
        ("q36_xnat_auxq_s0+aux", "... same, read out with the quote question"),
        ("q36_mixshuf_s0", "control: same mixture, SHUFFLED labels"),
    ],
    "q38": [
        ("base_q38", "untrained base model"),
        ("q38_nat_all_s0", "natural pairs only: all 2,383 conversations, 272 steps"),
        ("q38_single_s0", "natural only, single exchange"),
        ("q38_single_auxq_s0", "natural single exchange + auxiliary 'quote the text' target"),
        (
            "q38_single_auxq_s0+aux",
            "natural single exchange + auxiliary target, READ OUT WITH THE QUOTE QUESTION",
        ),
        ("q38_synpre_s0", "synthetic only: low + high dose"),
        ("q38_mix_s0", "natural + synthetic (low + high dose), 300 steps"),
    ],
}
TITLES = {"q36": "Qwen3.6-35B-A3B", "q38": "Qwen3.8-27B"}
OTHER = {"q36": "q38", "q38": "q36"}
# column -> (set file, metric)
COLS = [
    ("natural divergent, full conversation", "nat_div", "acc"),
    ("... within-pair", "nat_div", "paired"),
    ("... AUROC", "nat_div", "auroc"),
    ("natural, cut after divergent turn", "nat_trunc", "acc"),
    ("natural, single exchange", "nat_single", "acc"),
    ("identical pairs (null)", "nat_ident", "acc"),
    ("other model's natural divergent", "x{other}_nat_div", "acc"),
    ("own tokens vs same-span forgery, within-pair", "forge", "paired"),
    ("synthetic: 1 split", "syn_split_n1", "acc"),
    ("synthetic: 1 boundary shift", "syn_shift_n1", "acc"),
    ("synthetic: model-likely re-cut", "syn_likely", "acc"),
    ("synthetic: everything char-level", "syn_char_all", "acc"),
    ("placebo: 2 splits in USER turns", "placebo_split_n2", "acc"),
]
# what the tokenizer check (is any assistant span non-canonical?) scores; 100 where not listed.
# On forgeries both sides are non-canonical, so the check cannot tell them apart.
CEIL = {"nat_ident": 50.0, "placebo_split_n2": 50.0, "forge": 50.0}


def overview(m: str) -> tuple[str, dict]:
    """One row per detector, accuracy (%) with 95% CI on each test set."""
    head = "| detector (training data) | " + " | ".join(c for c, _, _ in COLS) + " |\n|" + "---|" * (len(COLS) + 1)  # fmt: skip
    ceil = "| **tokenizer check (ceiling)** | " + " | ".join(f"{CEIL.get(s, 100.0):.0f}" for _, s, _ in COLS) + " |"  # fmt: skip
    lines, js = [head, ceil], {}
    for ckpt, desc in DETECTORS[m]:
        ms = {c: metrics(load(ckpt, s.format(other=OTHER[m]))) for c, s, _ in COLS}
        if not any(ms.values()):
            continue
        js[ckpt] = {"desc": desc, **{c: v for c, v in ms.items() if v}}
        lines.append(
            f"| {desc} (`{ckpt}`) | " + " | ".join(fmt(ms[c], k) for c, _, k in COLS) + " |"
        )
    n = {c: next((v[c]["n_convs"] for v in js.values() if c in v), 0) for c, _, _ in COLS}
    ident = [r for ckpt in js for r in load(ckpt, "nat_ident")]
    same = sum(r["s_pos"] == r["s_neg"] for r in ident)
    js["_null"] = {"pairs": len(ident), "bit_identical": same}
    note = "Conversations per test set: " + ", ".join(f"{c}: {k}" for c, k in n.items() if k) + ". Each conversation is asked with 3 wordings (2 used in training, 1 held out). 50 = chance."  # fmt: skip
    note += f" Null check: over all detectors, {same} of {len(ident)} identical pairs (same ids sent twice) returned bit-identical scores, so their accuracy is exactly 50."  # fmt: skip
    return f"## {TITLES[m]}: every detector on every test set (accuracy %, 95% CI)\n\n{note}\n\n" + "\n".join(lines) + "\n", js  # fmt: skip


def distance_table(m: str) -> tuple[str, dict]:
    """Accuracy by distance (tokens between the last divergent token and the question) for the
    full, truncated and single-exchange versions of the natural test conversations, and for
    canonical conversations with one synthetic split / boundary shift (any position)."""
    edges = [0, 4, 16, 64, 128, 10**9]
    labels = [f"{a}-{b - 1}" if b < 10**9 else f"{a}+" for a, b in pairwise(edges)]
    lines, js = ["| detector | test version | " + " | ".join(f"distance {x}" for x in labels) + " |\n|" + "---|" * (len(labels) + 2)], {}  # fmt: skip
    for ckpt, desc in DETECTORS[m]:
        for name in ("nat_single", "nat_trunc", "nat_div", "syn_split_n1", "syn_shift_n1"):
            recs = load(ckpt, name)
            if not recs:
                continue
            cells = []
            for a, b in pairwise(edges):
                mm = metrics(sel(recs, dist_last_div_to_end=lambda x, a=a, b=b: a <= x < b), 300)
                cells.append(
                    f"{fmt(mm)} (n={mm['n_convs']})" if mm and mm["n_convs"] >= 20 else "-"
                )
                js[f"{ckpt}/{name}/{a}"] = mm
            lines.append(f"| `{ckpt}` | {name} | " + " | ".join(cells) + " |")
    return f"### {TITLES[m]}: accuracy by distance from the last divergent token to the question\n\nDistance = tokens after the last divergent token up to the end of the conversation (the question adds about 40 more). n = conversations.\n\n" + "\n".join(lines) + "\n", js  # fmt: skip


def tokcount_table(m: str) -> tuple[str, dict]:
    """Natural divergent pairs split by whether the native side has more / as many / fewer tokens
    than the canonical side: a detector of "more (or odder) tokens" shows up as > 50, 50, < 50."""
    strata = [("native has MORE tokens", lambda x: x > 0), ("same number of tokens", lambda x: x == 0), ("native has FEWER tokens", lambda x: x < 0)]  # fmt: skip
    lines, js = ["| detector | " + " | ".join(f"{lab}: accuracy | within-pair" for lab, _ in strata) + " |\n|" + "---|" * (2 * len(strata) + 1)], {}  # fmt: skip
    for ckpt, desc in DETECTORS[m]:
        recs = load(ckpt, "nat_div")
        if not recs:
            continue
        cells = []
        for lab, f in strata:
            mm = metrics(sel(recs, token_count_diff=f), 300)
            cells += [fmt(mm), fmt(mm, "paired")]
            js[f"{ckpt}/{lab}"] = mm
        lines.append(f"| {desc} (`{ckpt}`) | " + " | ".join(cells) + " |")
    n = [len({r["id"] for r in sel(load(DETECTORS[m][0][0], "nat_div"), token_count_diff=f)}) for _, f in strata]  # fmt: skip
    return f"### {TITLES[m]}: natural divergent test pairs by token-count difference\n\nConversations per stratum: {n[0]} / {n[1]} / {n[2]}. Accuracy and within-pair %, 95% CI.\n\n" + "\n".join(lines) + "\n", js  # fmt: skip


def think_table() -> tuple[str, dict]:
    """Reasoning-kept arm (Qwen3.8, thinking on, reasoning stays in the history)."""
    dets = [("base_q38", "untrained base model"), ("q38_think_auxq_s0", "trained on reasoning-kept natural pairs + auxiliary quote target, live/replay questions"), ("q38_think_auxq_s0+aux", "... read out with the quote question"), ("q38_think_auxq_s0@200+aux", "... step 200, quote question"), ("q38_think_auxq_s0@100+aux", "... step 100, quote question"), ("q38_mix_s0", "thinking-off detector (natural + synthetic mixture), transfer"), ("q38_synpre_s0", "thinking-off synthetic-only detector, transfer"), ("q38_single_auxq_s0+aux", "thinking-off single-exchange + auxiliary adapter, quote question, transfer")]  # fmt: skip
    rows, js = [], {}
    for ckpt, desc in dets:
        recs = load(ckpt, "think_test")
        for lab, sub in ((desc, recs), ("  ... divergent text never divergent in train", sel(recs, div_text_in_train=False)), ("  ... native has more tokens", sel(recs, token_count_diff=lambda x: x > 0)), ("  ... same number of tokens", sel(recs, token_count_diff=0)), ("  ... native has fewer tokens", sel(recs, token_count_diff=lambda x: x < 0))):  # fmt: skip
            if sub and (lab == desc or ckpt.startswith("q38_think_auxq_s0")):
                rows.append((f"{lab} (`{ckpt}`)" if lab == desc else lab, sub))
                js[f"{ckpt}/{lab.strip()}"] = metrics(sub, 300)
    return table("Reasoning-kept arm (Qwen3.8-27B): thinking on, reasoning kept in the history", "detector", rows, "Test set: divergent thinking-on conversations whose divergent turns answer prompts that never occur in the training conversations (weaker split than the main one: items and task families are not held out). Tokenizer check = 100."), js  # fmt: skip


def aux_curves() -> tuple[str, dict]:
    """The recipe that works (natural single-exchange pairs + auxiliary quote target): held-out
    accuracy by number of training conversations and by number of steps, both read-outs."""
    runs = [
        ("50 conversations, 120 steps", "q36_single_auxq_n50_s0"),
        ("200 conversations, 120 steps", "q36_single_auxq_n200_s0"),
        ("800 conversations, 120 steps", "q36_single_auxq_n800_s0"),
        ("all 3,055 conversations, 60 steps", "q36_single_auxq_s0@60"),
        ("all, 120 steps", "q36_single_auxq_s0@120"),
        ("all, 180 steps", "q36_single_auxq_s0@180"),
        ("all, 240 steps", "q36_single_auxq_s0"),
        ("all, 340 steps (continued)", "q36_single_auxq_c2_s0@100"),
        ("all, 440 steps", "q36_single_auxq_c2_s0@200"),
        ("all, 540 steps", "q36_single_auxq_c2_s0@300"),
        ("all, 640 steps", "q36_single_auxq_c2_s0"),
        (
            "curriculum: 240 steps single, then +100 on single + truncated + full",
            "q36_s2f_auxq_s0@100",
        ),
        ("curriculum, +200", "q36_s2f_auxq_s0@200"),
        ("curriculum, +300", "q36_s2f_auxq_s0@300"),
        ("curriculum, +400", "q36_s2f_auxq_s0"),
        ("only the quote target, 100 steps", "q36_single_auxonly_s0@100"),
        ("only the quote target, 200 steps", "q36_single_auxonly_s0@200"),
        ("only the quote target, 300 steps", "q36_single_auxonly_s0@300"),
        ("only the quote target, 400 steps", "q36_single_auxonly_s0"),
        ("trained on the OTHER model's (Qwen3.8) natural pairs, 240 steps", "q36_xnat_auxq_s0"),
    ]
    cols = [("quote question: single exchange", "+aux", "nat_single"), ("quote question: full conversation", "+aux", "nat_div"), ("live/replay questions: single exchange", "", "nat_single"), ("live/replay questions: full conversation", "", "nat_div")]  # fmt: skip
    lines, js = ["| training (Qwen3.6, natural single-exchange pairs + auxiliary quote target) | " + " | ".join(f"{c}: accuracy | within-pair" for c, _, _ in cols) + " |\n|" + "---|" * (2 * len(cols) + 1)], {}  # fmt: skip
    for label, ckpt in runs:
        ms = [metrics(load(ckpt + suf, name), 300) for _, suf, name in cols]
        if any(ms):
            js[ckpt] = dict(zip([c for c, _, _ in cols], ms))
            lines.append(f"| {label} (`{ckpt}`) | " + " | ".join(f"{fmt(mm)} | {fmt(mm, 'paired')}" for mm in ms) + " |")  # fmt: skip
    return "### Learning curves of the recipe that works (held-out natural divergent pairs, n = 1,198 conversations; tokenizer check = 100)\n\n" + "\n".join(lines) + "\n", js  # fmt: skip


def memorise_table() -> tuple[str, dict]:
    """Training loss of the memorisation runs (same few pairs seen again and again)."""
    lines, js = [], {}
    for name in ("q36_mem50_s0", "q36_mem50_long_s0", "q36_mem500_long_s0"):
        path = RES / "train" / f"{name}.jsonl"
        if not path.exists():
            continue
        steps = [r for r in read_jsonl(path) if r.get("event") == "step"]
        if not steps:
            continue
        start = next(r for r in read_jsonl(path) if r.get("event") == "start")
        last = steps[-50:]
        lp = np.array([x for r in last for x in r.get("lp", [])])
        fit = f"{100 * (np.exp(lp) > 0.9).mean():.0f}% / {100 * (np.exp(lp) > 0.5).mean():.0f}%" if len(lp) else "-"  # fmt: skip
        marks = [k for k in (25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000) if k <= len(steps)]  # fmt: skip
        traj = ", ".join(f"{k}: {np.mean([r['loss'] for r in steps[max(0, k - 25) : k]]):.3f}" for k in marks)  # fmt: skip
        js[name] = {"steps_done": len(steps), "planned": start["steps"], "n_pairs": start["n_pairs"], "lr": start["args"]["lr"], "loss_last50": float(np.mean([r["loss"] for r in last])), "trajectory": traj, "fit": fit}  # fmt: skip
        held = [metrics(load(name, x), 300) for x in ("nat_single", "nat_div")]
        js[name]["held_out"] = dict(zip(("nat_single", "nat_div"), held))
        lines.append(f"| `{name}` | {start['n_pairs']} | {start['args']['lr']} | {len(steps)} of {start['steps']} | {traj} | {js[name]['loss_last50']:.3f} | {fit} | {fmt(held[0])} / {fmt(held[0], 'paired') if held[0] else '-'} | {fmt(held[1])} / {fmt(held[1], 'paired') if held[1] else '-'} |")  # fmt: skip
    head = "| run | training pairs | learning rate | steps done | mean training loss over the 25 steps before step k | loss, last 50 steps | examples with p(correct answer) > 0.9 / > 0.5, last 50 steps | HELD-OUT single exchange: accuracy / within-pair (final checkpoint) | held-out full conversation |\n|---|---|---|---|---|---|---|---|---|\n"  # fmt: skip
    return "### Memorisation test: can the adapter fit a small fixed set of natural pairs?\n\nLoss is cross-entropy on the answer token; 0.693 = saying 50/50.\n\n" + head + "\n".join(lines) + "\n", js  # fmt: skip


def figure(js: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = {  # detectors drawn in the figure: (checkpoint, legend, colour, marker)
        "q36": [("base_q36", "untrained base model", "#7f7f7f", "x"), ("q36_nat_all_s0", "LoRA trained on natural pairs, live/replay answer only (286 steps, full conversations)", "#17becf", "v"), (FIG_NAT["q36"], "LoRA trained on natural pairs + auxiliary quote target (240 steps; quote question)", "#1f77b4", "o"), ("q36_s2f_auxq_s0", "... continued on full conversations (640 steps; live/replay questions; Qwen3.6 only)", "#08306b", "P"), ("q36_synheavy_s0", "LoRA trained on synthetic re-segmentation only", "#d95f02", "s"), (FIG_MIX["q36"], "LoRA trained on natural + synthetic", "#2ca02c", "D")],
        "q38": [("base_q38", "untrained base model", "#7f7f7f", "x"), ("q38_nat_all_s0", "LoRA trained on natural pairs, live/replay answer only (272 steps, full conversations)", "#17becf", "v"), (FIG_NAT["q38"], "LoRA trained on natural pairs + auxiliary quote target (240 steps; quote question)", "#1f77b4", "o"), ("q38_synpre_s0", "LoRA trained on synthetic re-segmentation only", "#d95f02", "s"), (FIG_MIX["q38"], "LoRA trained on natural + synthetic", "#2ca02c", "D")],
    }  # fmt: skip
    panels = [m for m in ("q36", "q38") if js.get(m, {}).get("overview")]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.6 * len(panels), 7.0), sharey=True, squeeze=False)  # fmt: skip
    cols = [c for c, _, k in COLS if k != "auroc"]
    y = np.arange(len(cols))[::-1]
    for ax, m in zip(axes[0], panels):
        ov = js[m]["overview"]
        dets = [d for d in show[m] if d[0] in ov and d[0] != "_null"]
        for j, (ckpt, label, colour, marker) in enumerate(dets):
            off = (j - (len(dets) - 1) / 2) * 0.15
            for yi, c in zip(y, cols):
                v = ov[ckpt].get(c)
                if v:
                    key = next(k for cc, _, k in COLS if cc == c)
                    a, lo, hi = (100 * x for x in v[key])
                    ax.errorbar(a, yi - off, xerr=[[a - lo], [hi - a]], fmt=marker, color=colour, capsize=2, ms=5, lw=1, label=label if yi == y[0] else None)  # fmt: skip
        for yi, (_, s, _) in zip(y, [x for x in COLS if x[2] != "auroc"]):
            ax.plot(CEIL.get(s, 100.0), yi, marker="|", color="k", ms=16, mew=2, label="tokenizer check (ceiling)" if yi == y[0] else None)  # fmt: skip
        ax.axvline(50, color="k", ls="--", lw=1, label="chance")
        ax.set_yticks(
            y, [c.replace("... within-pair", "same, within-pair %") for c in cols], fontsize=9
        )
        ax.set_xlim(25, 103)
        ax.set_xlabel("accuracy, % (95% bootstrap CI over conversations)")
        ax.set_title(f"{TITLES[m]}: 'live or replay?' detectors by test set", fontsize=11)
        ax.grid(axis="x", alpha=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "e2_detector.png", dpi=160)


# detectors drawn in the figure as "trained on natural pairs" / "natural + synthetic"
FIG_NAT = {"q36": "q36_single_auxq_s0+aux", "q38": "q38_single_auxq_s0+aux"}
FIG_MIX = {"q36": "q36_mix_s0", "q38": "q38_mix_s0"}
DETAIL = {
    "q36": ["q36_s2f_auxq_s0", "q36_s2f_auxq_s0+aux", "q36_single_auxq_s0+aux", "q36_auxq_s0+aux", "q36_synheavy_s0", "q36_syn_s0", "q36_mix_s0", "base_q36"],
    "q38": ["q38_single_auxq_s0+aux", "q38_mix_s0", "q38_synpre_s0", "base_q38"],
}  # fmt: skip


def main() -> None:
    md, js = [], {}
    for m in ("q36", "q38"):
        t, j = overview(m)
        js[m] = {"title": TITLES[m], "overview": j}
        md.append(t)
        t, js[m]["distance"] = distance_table(m)
        md.append(t)
        t, js[m]["token_count"] = tokcount_table(m)
        md.append(t)
    t, js["selfll"] = selfll_table()
    md.append(t)
    t, js["nonneural"] = nonneural_table()
    md.append(t)
    t, js["aux_curves"] = aux_curves()
    md.insert(2, t)
    t, js["memorise"] = memorise_table()
    md.append(t)
    t, js["think"] = think_table()
    md.append(t)
    for m in ("q36", "q38"):
        t, js[m]["tokenizer_baseline"] = baseline_table("Qwen3.6-35B-A3B" if m == "q36" else "Qwen3.8-27B")  # fmt: skip
        md.append(t)
        for ckpt in DETAIL[m]:
            desc = dict(DETECTORS[m]).get(ckpt, ckpt)
            t, j = detector_tables(ckpt, m, OTHER[m], f"{TITLES[m]}: {desc}")
            if t:
                md.append(t)
                js[m][ckpt] = j
    (RES / "tables.md").write_text("\n".join(md))
    (RES / "metrics.json").write_text(json.dumps(js, indent=1))
    figure(js)
    print("\n".join(md)[:5000])


if __name__ == "__main__":
    import sys

    pack() if sys.argv[1:] == ["pack"] else main()
