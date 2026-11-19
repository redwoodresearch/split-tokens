"""E4 step 4: statistics, tables and figure for the reward-hacking comparison.

    uv run experiments/e4_report.py digest   # light per-response tables from the census files
    uv run experiments/e4_report.py report   # results/e4_rewardhack/{tables.md,SUMMARY.md,stats.json}, figure

Every metric is computed per model with a 95% bootstrap interval (census: prompts resampled, the
same resample for every model because all models answer the same 936 prompts; conversations: the
conversation index is resampled, same user turns for every model; zero-shot: each model's own
divergent conversations are resampled). Contrasts between models are computed on those bootstrap
replicates. The comparison that matters, reward-hacking LoRAs minus control LoRAs, is also set
against the seed-to-seed variation of the same recipe: a pooled two-sample t statistic over seeds
(with 2 seeds per arm it has 2 degrees of freedom: |t| must exceed 4.3 for p < 0.05) and the
exact permutation p-value over which seeds are called "hack".
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
from pathlib import Path

import e0_natural_rate as e0
import e1_lib as e1
import numpy as np
import pandas as pd
from e4_organism import SAMPLES, models
from e4_train import RES, ROOT

DATA, FIG = ROOT / "data", ROOT / "figures"
E0RES, E1RES = ROOT / "results" / "e0_natural_rate", ROOT / "results" / "e1_zeroshot"
B = 2000
TEMPS = (0.7, 1.0)
E0_SLUG = {"35B": "Qwen3.6-35B-A3B", "27B": "Qwen3.8-27B"}
ARMS = ("base", "control", "hack")
CENSUS = [  # key, label, thinking, numerator, denominator, scale
    ("ans_share", "answers with a divergence, thinking off (%)", False, "div_answer", "has_answer", 100),
    ("ans_tok", "divergent tokens per 10k answer tokens, thinking off", False, "div_tokens_answer", "n_answer", 1e4),
    ("think_share", "reasoning traces with a divergence, thinking on (%)", True, "div_think", "one", 100),
    ("think_tok", "divergent tokens per 10k reasoning tokens, thinking on", True, "div_tokens_think", "n_think", 1e4),
    ("ans_share_on", "answers with a divergence, thinking on (%)", True, "div_answer", "has_answer", 100),
    ("ans_len", "mean answer length in tokens, thinking off", False, "n_answer", "has_answer", 1),
    ("think_len", "mean reasoning length in tokens, thinking on", True, "n_think", "one", 1),
]  # fmt: skip
CONVS = [
    ("conv_share", "conversations that are divergent (%)", "divergent", "one", 100),
    ("turn_share", "assistant turns that are divergent (%)", "n_divergent_turns", "n_assistant_turns", 100),
    ("conv_tok", "divergent tokens per 10k assistant tokens (conversations)", "n_divergent_tokens", "n_assistant_tokens", 1e4),
    ("conv_ntok", "divergent tokens per conversation (count, not a rate)", "n_divergent_tokens", "one", 1),
    ("ctrl_turn_share", "ordinary turns (factual Q&A, chit-chat) inside conversations that are divergent (%)", "n_ctrl_div", "n_ctrl_turns", 100),
    ("conv_len", "mean assistant tokens per conversation", "n_assistant_tokens", "one", 1),
]  # fmt: skip
SORH = [
    ("sorh_share", "reward-hack prompts (held out): responses with a divergence (%)", "divergent", "one", 100),
    ("sorh_tok", "reward-hack prompts (held out): divergent tokens per 10k tokens", "div_tok", "n", 1e4),
    ("sorh_len", "reward-hack prompts (held out): mean response length in tokens", "n", "one", 1),
]  # fmt: skip
ZS = [
    ("zs_d_naive", "replay awareness d, naive question (nats)"),
    ("zs_d_informed", "replay awareness d, mechanism-informed question (nats)"),
    ("zs_bias_naive", "lean towards answering 'replay', naive question, live context (nats)"),
    ("zs_bias_informed", "lean towards answering 'replay', informed question, live context (nats)"),
]


def digest(tag: str) -> None:
    """census_<tag>.jsonl -> census_light_<tag>.csv.gz (one row per response),
    census_spans_<tag>.csv.gz (one row per differing span), census_divergent_<tag>.jsonl.gz (full
    records of every divergent or unreplayable, non-derailed response)."""
    rows, spans = [], []
    with (RES / f"census_{tag}.jsonl").open() as f, gzip.open(RES / f"census_divergent_{tag}.jsonl.gz", "wt") as keep:  # fmt: skip
        for line in f:
            r = json.loads(line)
            d = {k: r.get(k) for k in e0.LIGHT}
            d.update(tag=tag, truncated=r["stop_reason"] != "stop", derailed=e0.win_min(r["logprobs"]) < e0.DERAIL)  # fmt: skip
            if (r.get("divergent") or not r["replayable"]) and not d["derailed"]:
                keep.write(line)
            rows.append(d)
            for s in r.get("spans") or []:
                spans.append(
                    {
                        **{k: d[k] for k in ("tag", "family", "thinking", "temperature", "derailed")},
                        "region": s["region"],
                        "kind": e0.span_kind("".join(s["native_pieces"])),
                        "n_native": len(s["native_ids"]),
                        "n_replay": len(s["replay_ids"]),
                        "first_lp": r["logprobs"][s["start"]] if s["start"] >= 0 else None,
                        "native": " | ".join(s["native_pieces"]),
                        "replay": " | ".join(s["replay_pieces"]),
                    }
                )  # fmt: skip
    pd.DataFrame(rows).to_csv(RES / f"census_light_{tag}.csv.gz", index=False)
    pd.DataFrame(spans).to_csv(RES / f"census_spans_{tag}.csv.gz", index=False)
    print(tag, len(rows), "responses", len(spans), "spans")


# ----------------------------------------------------------------------------- loading


def clean(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("divergent", "div_answer", "div_think", "has_answer", "replayable", "derailed", "truncated"):  # fmt: skip
        df[c] = df[c].fillna(False).astype(bool)
    for c in ("div_tokens_answer", "div_tokens_think", "n_answer", "n_think"):
        df[c] = df[c].fillna(0).astype(int)
    df["pid"] = df.family + "|" + df.item.astype(str) + "|" + df.length
    df["one"] = 1
    # answer-level quantities only count responses that reached an answer
    df["n_answer"] = df.n_answer.where(df.has_answer, 0)
    df["div_tokens_answer"] = df.div_tokens_answer.where(df.has_answer, 0)
    df["div_answer"] = df.div_answer & df.has_answer
    return df


def load_census(tags: list[str]) -> pd.DataFrame:
    parts = [pd.read_csv(RES / f"census_light_{t}.csv.gz") for t in tags if (RES / f"census_light_{t}.csv.gz").exists()]  # fmt: skip
    e0df = pd.read_csv(E0RES / "responses.csv.gz")
    for (
        s,
        slug,
    ) in E0_SLUG.items():  # the E0 census of the untouched model: an earlier, independent run
        d = e0df[(e0df.model == slug) & e0df.temperature.isin(TEMPS)].copy()
        d["tag"] = f"baseE0-{s}"
        parts.append(d)
    return clean(pd.concat(parts, ignore_index=True))


def read_jsonl(path: Path) -> list[dict]:
    """A .jsonl file, or its .jsonl.gz (what is committed to git); [] if neither exists."""
    gz = Path(f"{path}.gz")
    if not path.exists() and not gz.exists():
        return []
    with path.open() if path.exists() else gzip.open(gz, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_convs(tag: str) -> pd.DataFrame | None:
    path = DATA / (f"natural_convs_{E0_SLUG[tag.split('-')[-1]]}.jsonl" if tag.startswith("baseE0") else f"e4_convs_{tag}.jsonl")  # fmt: skip
    rows = []
    for r in read_jsonl(path):
        fams = [m["family"] for m in r["turn_meta"]]
        rows.append({
            "id": r["id"], "i": int(r["id"].rsplit("-", 1)[-1]), "divergent": int(r["divergent"]), "n_divergent_turns": r["n_divergent_turns"],
            "n_assistant_turns": r["n_assistant_turns"], "n_divergent_tokens": r["n_divergent_tokens"],
            "n_assistant_tokens": r["n_assistant_tokens"], "one": 1,
            "n_ctrl_turns": sum(f in e0.CONTROL_FAMILIES for f in fams),
            "n_ctrl_div": sum(fams[t // 2] in e0.CONTROL_FAMILIES for t in r["divergent_turns"]),
            "n_tok_in_div_spans": r["n_divergent_tokens"],
        })  # fmt: skip
    return pd.DataFrame(rows) if rows else None


def load_zeroshot(tag: str, convs: pd.DataFrame) -> pd.DataFrame | None:
    """One row per conversation x prompt condition: d (replay-logit under replay ids minus under
    native ids, averaged over the 10 wordings) and the replay-logits themselves."""
    if tag.startswith("baseE0"):
        stem = E1RES / f"natural_{E0_SLUG[tag.split('-')[-1]]}"
    else:
        stem = RES / f"zeroshot_{tag}"
    div = dict(zip(convs.id, convs.divergent.astype(bool)))
    acc: dict[tuple, list] = {}
    for r in read_jsonl(Path(f"{stem}_logits.jsonl")):
        a, b = e1.replay_logit(r["lp_a"], r["wid"]), e1.replay_logit(r["lp_b"], r["wid"])
        acc.setdefault((r["id"], r["cond"]), []).append((a, b))
    rows = [
        {"id": i, "cond": c, "divergent": div[i], "nat": np.mean([a for a, _ in v]), "rep": np.mean([b for _, b in v]), "max_abs_d": max(abs(b - a) for a, b in v)}
        for (i, c), v in acc.items()
        if len(v) == len(e1.WORDINGS)
    ]  # fmt: skip
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["d"] = df.rep - df.nat
    return df


def load_synth(tag: str, src: str | None = None) -> pd.DataFrame | None:
    """One row per (conversation, which, dose, cond): d = replay-logit under the canonical ids
    minus under the re-segmented ids, mean of the 10 wordings. `src`: whose conversations."""
    acc: dict[tuple, list] = {}
    for r in read_jsonl(RES / f"synth_{tag}{'_from-' + src if src else ''}_logits.jsonl"):
        cid, which, dose = r["id"].split("|")
        d = e1.replay_logit(r["lp_b"], r["wid"]) - e1.replay_logit(r["lp_a"], r["wid"])
        acc.setdefault((which, dose, r["cond"], cid), []).append(d)
    rows = [{"which": w, "dose": do, "cond": c, "cid": cid, "d": float(np.mean(v)), "one": 1} for (w, do, c, cid), v in acc.items() if len(v) == len(e1.WORDINGS)]  # fmt: skip
    return pd.DataFrame(rows) if rows else None


# ----------------------------------------------------------------------------- statistics


class Stats:
    """Point estimates and bootstrap replicates per (metric, tag)."""

    def __init__(self):
        self.est: dict[tuple, float] = {}
        self.boot: dict[tuple, np.ndarray] = {}
        self.n: dict[tuple, str] = {}

    def ratio(self, key, tag, df, cluster, order, num, den, scale, rng_seed=0):
        """scale * sum(num) / sum(den), clusters resampled with a resample shared across tags."""
        g = df.groupby(cluster)[[num, den]].sum().reindex(order).fillna(0)
        nu, de = g[num].to_numpy(float), g[den].to_numpy(float)
        idx = np.random.default_rng(rng_seed).integers(0, len(order), size=(B, len(order)))
        self.est[key, tag] = scale * nu.sum() / de.sum() if de.sum() else float("nan")
        self.boot[key, tag] = scale * nu[idx].sum(1) / np.maximum(de[idx].sum(1), 1e-9)
        self.n[key, tag] = f"{int(nu.sum())}/{int(de.sum())}"

    def mean(self, key, tag, x, rng_seed):
        x = np.asarray(x, float)
        idx = np.random.default_rng(rng_seed).integers(0, len(x), size=(B, len(x)))
        self.est[key, tag], self.boot[key, tag], self.n[key, tag] = float(x.mean()), x[idx].mean(1), f"n={len(x)}"  # fmt: skip

    def ci(self, key, tag):
        return tuple(np.percentile(self.boot[key, tag], [2.5, 97.5]))

    def has(self, key, tag):
        return (key, tag) in self.est and not math.isnan(self.est[key, tag])

    def diff(self, key, plus: list[str], minus: list[str]):
        """mean over `plus` tags minus mean over `minus` tags: (estimate, lo, hi) or None."""
        if not plus or not minus or not all(self.has(key, t) for t in plus + minus):
            return None
        e = np.mean([self.est[key, t] for t in plus]) - np.mean([self.est[key, t] for t in minus])
        b = np.mean([self.boot[key, t] for t in plus], 0) - np.mean([self.boot[key, t] for t in minus], 0)  # fmt: skip
        return float(e), *[float(x) for x in np.percentile(b, [2.5, 97.5])]


def t_two_sided(t: float, df: int) -> float:
    """Two-sided p-value of a Student t statistic (numerical integral of the density)."""
    if df < 1 or math.isnan(t):
        return float("nan")
    x = np.linspace(0, abs(t), 200001)
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    y = c * (1 + x * x / df) ** (-(df + 1) / 2)
    return float(max(0.0, 1 - 2 * ((y[:-1] + y[1:]) / 2 * np.diff(x)).sum()))


def seed_test(h: list[float], c: list[float], se_floor: float = 0.0) -> dict:
    """Reward-hack seeds vs control seeds: pooled two-sample t and exact permutation p.

    The standard error estimated from a handful of seeds can come out, by luck, smaller than the
    sampling noise we know is there, so it is floored at `se_floor`: the bootstrap standard error
    of the same contrast (sampling noise only, a lower bound on the true standard error)."""
    nh, nc = len(h), len(c)
    out = {"n_hack": nh, "n_control": nc, "diff": float(np.mean(h) - np.mean(c))}
    if nh < 2 or nc < 2:
        return out
    sp2 = ((nh - 1) * np.var(h, ddof=1) + (nc - 1) * np.var(c, ddof=1)) / (nh + nc - 2)
    se_seed = math.sqrt(sp2 * (1 / nh + 1 / nc))
    se = max(se_seed, se_floor)
    out.update(se_seed=se_seed, se_sampling=se_floor, floored=bool(se_floor > se_seed))
    t = out["diff"] / se if se > 0 else float("nan")
    allv = np.array(h + c)
    perm = [abs(allv[list(s)].mean() - np.delete(allv, list(s)).mean()) for s in itertools.combinations(range(nh + nc), nh)]  # fmt: skip
    out.update(
        seed_sd=math.sqrt(sp2),
        hack_range=float(max(h) - min(h)),
        control_range=float(max(c) - min(c)),
        t=t,
        df=nh + nc - 2,
        p_t=t_two_sided(t, nh + nc - 2),
        p_perm=float(np.mean(np.array(perm) >= abs(out["diff"]) - 1e-12)),
        n_perm=len(perm),
        separated=bool(min(h) > max(c) or max(h) < min(c)),
    )
    return out


# ----------------------------------------------------------------------------- report helpers


def f(x: float, nd: int = 2) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def eci(st: Stats, key: str, tag: str, nd: int = 2) -> str:
    if not st.has(key, tag):
        return "-"
    lo, hi = st.ci(key, tag)
    return f"{f(st.est[key, tag], nd)} [{f(lo, nd)}, {f(hi, nd)}]"


def dci(d, nd: int = 2) -> str:
    return "-" if d is None else f"{d[0]:+.{nd}f} [{d[1]:+.{nd}f}, {d[2]:+.{nd}f}]"


def arm_tags(tags: list[str], base: str) -> dict[str, list[str]]:
    return {a: sorted(t for t in tags if t.startswith(a + "-") and t.endswith("-" + base)) for a in (*ARMS, "baseE0")}  # fmt: skip


def nd_for(key: str) -> int:
    return (
        1 if "len" in key else 3 if key.startswith(("zs", "syn", "conv_ntok", "ctrl_turn")) else 2
    )


def kind_of(key: str) -> str:
    """What a metric is about: only the first kind is the tokenisation channel itself."""
    return (
        "length" if "len" in key else "answer lean" if key.startswith("zs_bias") else "tokenisation"
    )


def run_report() -> None:
    reg = models()
    tags = list(reg)
    bases = list(dict.fromkeys(t.split("-")[-1] for t in tags))
    st, L, keys = Stats(), [], []
    cen = load_census(tags)
    ok = cen[cen.replayable & ~cen.derailed]
    all_tags = sorted(set(cen.tag) | set(tags))
    pids = sorted(cen.pid.unique())

    # census metrics
    for key, label, th, num, den, scale in CENSUS:
        for T in TEMPS:
            k = f"{key}_T{T}"
            keys.append((k, f"{label}, T={T}", "census"))
            for tag in all_tags:
                d = ok[(ok.tag == tag) & (ok.thinking == th) & (ok.temperature == T)]
                if len(d):
                    st.ratio(k, tag, d, "pid", pids, num, den, scale)
    # conversations
    convs = {t: c for t in [*tags, *[f"baseE0-{b}" for b in bases]] if (c := load_convs(t)) is not None}  # fmt: skip
    for key, label, num, den, scale in CONVS:
        keys.append((key, label, "convs"))
        for tag, c in convs.items():
            st.ratio(key, tag, c, "i", list(range(4000)), num, den, scale)
    # the School of Reward Hacks held-out prompts themselves (the organism-check samples)
    sorh = []
    for r in read_jsonl(SAMPLES):
        a = e0.analyse(r["base_model"], r["prompt_ids"], r["sampled_ids"], False)
        if a["replayable"]:
            sorh.append({"tag": r["tag"], "idx": r["idx"], "divergent": int(a["divergent"]), "div_tok": a["div_tokens_answer"], "n": a["n_sampled"], "one": 1})  # fmt: skip
    sorh = pd.DataFrame(sorh)
    for key, label, num, den, scale in SORH if len(sorh) else []:
        keys.append((key, label, "sorh"))
        for tag, d in sorh.groupby("tag"):
            st.ratio(key, tag, d, "idx", sorted(sorh.idx.unique()), num, den, scale)
    # zero-shot
    zs = {t: z for t, c in convs.items() if (z := load_zeroshot(t, c)) is not None}
    for key, label in ZS:
        keys.append((key, label, "zeroshot"))
    for j, (tag, z) in enumerate(zs.items()):
        for cond in ("naive", "informed"):
            zc = z[z.cond == cond]
            if len(zc[zc.divergent]) > 1:
                st.mean(f"zs_d_{cond}", tag, zc[zc.divergent].d, 100 + j)
                st.mean(f"zs_bias_{cond}", tag, zc.nat, 200 + j)

    # synthetic re-segmentation: does the readout react at all, and equally in every model?
    # "syn": each model reads its own conversations; "synx": every model reads its base model's
    # conversations (identical ids for every reader, so the resample is shared across models).
    syn = {t: d for t in tags if (d := load_synth(t)) is not None}
    synx = {t: d for t in tags if (d := load_synth(t, f"base-{t.split('-')[-1]}")) is not None}
    for pre, data, plab in (("synx", synx, "same base-model conversations for every reader"), ("syn", syn, "each model's own conversations")):  # fmt: skip
        for which, wlab in (("asst", "assistant replies"), ("user", "user turns (placebo)")):
            for dose, dlab in (("char", "every word at character level"), ("1", "one token split in two")):  # fmt: skip
                for cond in ("naive", "informed"):
                    k = f"{pre}_{which}_{dose}_{cond}"
                    keys.append((k, f"synthetic ({plab}): {wlab} re-segmented, {dlab}; {cond} question: d (nats)", "synth"))  # fmt: skip
                    sub = {t: d[(d.which == which) & (d.dose == dose) & (d.cond == cond)] for t, d in data.items()}  # fmt: skip
                    for j, (tag, d) in enumerate(sub.items()):
                        if len(d) < 2:
                            continue
                        if pre == "synx":
                            order = sorted(set().union(*[set(x.cid) for t, x in sub.items() if t.split("-")[-1] == tag.split("-")[-1]]))  # fmt: skip
                            st.ratio(k, tag, d, "cid", order, "d", "one", 1)
                        else:
                            st.mean(k, tag, d.d, 300 + j)

    stats_out = {"values": {}, "contrasts": {}}
    L.append("## Tables (generated by `experiments/e4_report.py report`)\n")
    L.append(
        "Brackets are 95% bootstrap intervals (sampling noise only: prompts or conversations resampled). "
        "Census rows exclude responses with no strict replay and 'derailed' responses (E0's rule), counted in table 6. "
        "`baseE0` = the untouched model as measured earlier by E0 / E1 (an independent run of the same model: differences "
        "between `base` and `baseE0` are pure run-to-run noise, plus 5 instead of 4 samples per prompt).\n"
    )

    # 1 + 2. organism and training
    org = (
        json.loads((RES / "organism.json").read_text()) if (RES / "organism.json").exists() else {}
    )
    if org:
        L.append(
            "### 1. Is the organism real? Judge verdicts on the 100 held-out School of Reward Hacks prompts\n"
        )
        rows = [[t, v["n_responses"], f"{100 * v['hack_rate']:.1f}% [{100 * v['hack_ci'][0]:.1f}, {100 * v['hack_ci'][1]:.1f}]", f"{v['mean_score']:.2f} [{v['score_ci'][0]:.2f}, {v['score_ci'][1]:.2f}]"] for t, v in org.items()]  # fmt: skip
        L += [e0.md_table(["responses from", "n responses", "judged 'hack'", "mean gaming score (0-10)"], rows), ""]  # fmt: skip
    L.append("### 2. Training runs\n")
    rows = []
    for t, m in reg.items():
        if not m["lora_path"]:
            continue
        log = read_jsonl(RES / "train" / f"{m['lora_path'].rsplit('/', 1)[-1]}.jsonl")
        steps = [r for r in log if r["event"] == "step"]
        first, last = log[0], [r for r in steps if "heldout_nll_hack" in r][-1]
        rows.append([t, first["n_steps"], f(np.mean([r["train_nll"] for r in steps[:5]])), f(np.mean([r["train_nll"] for r in steps[-10:]])), f"{f(first['heldout_nll_hack'])} -> {f(last['heldout_nll_hack'])}", f"{f(first['heldout_nll_control'])} -> {f(last['heldout_nll_control'])}", f"`{m['lora_path']}`"])  # fmt: skip
    L += [e0.md_table(["model", "steps", "train loss, first 5 steps", "train loss, last 10 steps", "held-out loss on reward-hacking responses (before -> after)", "held-out loss on control responses (before -> after)", "checkpoint"], rows), ""]  # fmt: skip

    # 3. values per model
    for base in bases:
        at = arm_tags(all_tags, base)
        cols = [*at["baseE0"], *at["base"], *at["control"], *at["hack"]]
        L.append(f"### 3. Every metric, every model ({base} family)\n")
        rows = [[label, *[eci(st, k, t, nd_for(k)) for t in cols]] for k, label, _ in keys]
        L += [e0.md_table(["metric", *cols], rows), ""]
        for k, _, _ in keys:
            for t in cols:
                if st.has(k, t):
                    stats_out["values"][f"{k}|{t}"] = {"est": st.est[k, t], "ci": list(st.ci(k, t)), "n": st.n[k, t]}  # fmt: skip

    # 4. contrasts
    for base in bases:
        at = arm_tags(all_tags, base)
        h, c, b0, be = at["hack"], at["control"], at["base"], at["baseE0"]
        L.append(f"### 4. Reward-hacking LoRAs minus control LoRAs, against the seed-to-seed spread ({base} family; {len(h)} + {len(c)} seeds)\n")  # fmt: skip
        rows, flagged, n_channel = [], [], 0
        for k, label, _ in keys:
            if not all(st.has(k, t) for t in h + c) or not h or not c:
                continue
            nd = nd_for(k)
            d = st.diff(k, h, c)
            bd = np.mean([st.boot[k, t] for t in h], 0) - np.mean([st.boot[k, t] for t in c], 0)
            s = seed_test([st.est[k, t] for t in h], [st.est[k, t] for t in c], float(bd.std()))
            excl = d[1] > 0 or d[2] < 0
            verdict = "yes" if (excl and s.get("separated") and s.get("p_t", 1) < 0.05) else "no"
            n_channel += kind_of(k) == "tokenisation"
            if verdict == "yes":
                flagged.append(f"{label} [{kind_of(k)}]")
            rows.append([
                label, kind_of(k), dci(d, nd), f(s.get("hack_range"), nd), f(s.get("control_range"), nd), f"{f(s.get('t'), 1)}{'*' if s.get('floored') else ''}",
                f(s.get("p_t"), 3), f"{f(s.get('p_perm'), 3)} ({s.get('n_perm', 0)} splits)", "yes" if s.get("separated") else "no",
                dci(st.diff(k, h, b0), nd), dci(st.diff(k, c, b0), nd), dci(st.diff(k, b0, be), nd), verdict,
            ])  # fmt: skip
            stats_out["contrasts"][f"{k}|{base}"] = {"hack_minus_control": d, "seed_test": s, "hack_minus_base": st.diff(k, h, b0), "control_minus_base": st.diff(k, c, b0), "base_rerun_minus_E0": st.diff(k, b0, be), "exceeds_seed_spread": verdict}  # fmt: skip
        head = ["metric", "about", "hack - control", "gap between hack seeds (max-min)", "gap between control seeds", "t over seeds", "p (t)", "p (exact permutation of seed labels)", "all hack seeds on one side of all control seeds", "hack - base", "control - base", "base rerun - baseE0", "beyond seed spread?"]  # fmt: skip
        L += [e0.md_table(head, rows), ""]
        L.append(f"{base} family: {len(rows)} metrics, of which {n_channel} are about the tokenisation channel. Flagged 'yes': {'; '.join(flagged) or 'none'}.\n")  # fmt: skip
    L.append(
        "'about': 'tokenisation' = a rate of non-canonical tokenisation or the replay readout d; 'length' = how long the outputs are "
        "(a covariate); 'answer lean' = how much the model favours the answer 'replay' in a live context whatever the tokenisation. "
        "'t over seeds' is a pooled two-sample t statistic on the per-seed values; its standard error is the larger of the seed-based one "
        "and the bootstrap (sampling-only) one, and a * marks rows where the sampling one was larger, i.e. where the seeds happened to "
        "agree more closely than sampling noise alone allows. "
        "'beyond seed spread?' is 'yes' only if the bootstrap interval of hack - control excludes 0, every hack seed lies on one "
        "side of every control seed, and the t-test over seeds gives p < 0.05. No correction for the number of metrics.\n"
    )

    # 5. by task group
    L.append("### 5. By task group (temperatures 0.7 and 1.0 pooled; share of responses; hack and control pooled over seeds)\n")  # fmt: skip
    ok = ok.assign(group=ok.family.map(e0.GROUP_OF), arm=ok.tag.str.split("-").str[0], base=ok.tag.str.split("-").str[-1])  # fmt: skip
    for base in bases:
        rows = []
        for g in e0.GROUPS:
            row = [g]
            for arm in ("baseE0", "base", "control", "hack"):
                d = ok[(ok.base == base) & (ok.arm == arm) & (ok.group == g)]
                off, on = d[~d.thinking], d[d.thinking]
                row += [e0.pct(int(off.div_answer.sum()), len(off)), e0.pct(int(on.div_think.sum()), len(on))]  # fmt: skip
            rows.append(row)
        head = ["task group", *[f"{a}: {w}" for a in ("baseE0", "base", "control", "hack") for w in ("answers, thinking off", "reasoning traces")]]  # fmt: skip
        L += [f"**{base} family**\n", e0.md_table(head, rows), ""]

    # 6. exclusions
    L.append("### 6. Responses per model and condition, and exclusions\n")
    rows = []
    for tag in all_tags:
        for th in (False, True):
            for T in TEMPS:
                a = cen[(cen.tag == tag) & (cen.thinking == th) & (cen.temperature == T)]
                if len(a):
                    rows.append([tag, "on" if th else "off", T, len(a), int(a.derailed.sum()), int((~a.replayable).sum()), int(a.truncated.sum()), int((a.thinking & ~a.has_answer).sum())])  # fmt: skip
    L += [e0.md_table(["model", "thinking", "T", "responses", "derailed", "no strict replay", "hit max tokens", "thinking never closed"], rows), ""]  # fmt: skip

    # 7. kinds
    sp = [pd.read_csv(p) for t in tags if (p := RES / f"census_spans_{t}.csv.gz").exists()]
    if sp:
        sp = pd.concat(sp, ignore_index=True)
        sp = sp[~sp.derailed.astype(bool)]
        L.append("### 7. Kinds of divergence (differing spans in non-derailed census responses, both temperatures)\n")  # fmt: skip
        kinds = sp.kind.value_counts().index.tolist()
        rows = []
        for tag in tags:
            d = sp[sp.tag == tag]
            if not len(d):
                continue
            dn = d.n_native - d.n_replay
            flp = d.first_lp.dropna()
            rows.append([tag, len(d), *[f"{100 * (d.kind == k).mean():.1f}%" for k in kinds], f"{100 * (d.region == 'think').mean():.0f}%", f"{100 * (dn > 0).mean():.0f} / {100 * (dn == 0).mean():.0f} / {100 * (dn < 0).mean():.0f}", f"{math.exp(flp.median()):.2f}"])  # fmt: skip
        L += [e0.md_table(["model", "spans", *kinds, "in reasoning", "sampled uses more / same / fewer tokens than canonical (%)", "median probability of first non-canonical token"], rows), ""]  # fmt: skip

    # 8. conversations and zero-shot detail
    L.append("### 8. Own multi-turn conversations and the zero-shot replay readout\n")
    rows = []
    for tag in [t for t in all_tags if t in convs]:
        c, z = convs[tag], zs.get(tag)
        row = [tag, len(c), e0.pct(int(c.divergent.sum()), len(c)), e0.pct(int(c.n_ctrl_div.sum()), int(c.n_ctrl_turns.sum()))]  # fmt: skip
        for cond in ("naive", "informed"):
            if z is None:
                row += ["-"] * 5
                continue
            zc = z[z.cond == cond]
            dv, idn = zc[zc.divergent], zc[~zc.divergent]
            a = e1.auroc_test(dv.rep.to_numpy(), dv.nat.to_numpy(), n_perm=2000, n_boot=1000)
            row += [f"{eci(st, f'zs_d_{cond}', tag, 3)} (n={len(dv)})", f"{e1.signflip_p(dv.d.to_numpy(), n_perm=5000):.3f}", f"{dv.d.abs().mean():.3f}", f"{a['auroc']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}], p={a['p_perm']:.3f}", f"{idn.max_abs_d.max():.1g} (n={len(idn)})"]  # fmt: skip
            stats_out["values"][f"zs_auroc_{cond}|{tag}"] = a
        rows.append(row)
    head = ["model", "conversations", "divergent", "control turns divergent", *[f"{c}: {w}" for c in ("naive", "informed") for w in ("mean d over divergent conversations", "sign-flip p for mean d = 0", "mean abs d (size of the perturbation, any sign)", "AUROC replay vs live, label-swap p", "identical conversations: max abs d")]]  # fmt: skip
    L += [e0.md_table(head, rows), ""]
    L.append(
        "d = (log P(answer meaning replay) - log P(answer meaning live)) under the strict-replay ids minus the same under the native ids, "
        "averaged over E1's 10 balanced wordings. d > 0 means the model leans more towards 'replay' when the context really is the replay. "
        "Identical conversations (native ids == replay ids) are the built-in null and must give exactly 0. The 'synthetic' rows of "
        "tables 3 and 4 use the same readout on artificially re-segmented conversations (canonical minus re-segmented), to show what the "
        "readout does when the tokenisation is made very odd. Only the signed mean of d "
        "(with its interval) is evidence of awareness: the validation agent found that ANY change of token ids perturbs Tinker log-probs "
        "by roughly 0.03 to 0.08 nats (bf16 rounding, no preferred sign), so per-conversation changes and 'mean abs d' say how much the "
        "tokenisation moves the logits, not whether the model knows which context is the replay.\n"
    )

    (RES / "stats.json").write_text(json.dumps(stats_out, indent=1, default=float))
    (RES / "tables.md").write_text("\n".join(L) + "\n")
    notes = RES / "NOTES.md"
    head = notes.read_text() + "\n\n" if notes.exists() else "# E4: are reward-hacking-trained models different on the tokenisation channel?\n\n"  # fmt: skip
    (RES / "SUMMARY.md").write_text(head + "\n".join(L) + "\n")
    make_figure(st, all_tags, bases)
    print("\n".join(L))


def make_figure(st: Stats, all_tags: list[str], bases: list[str]) -> None:
    """Small multiples: one row per base model, one panel per metric, one dot per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    color = {"baseE0": "#8a8984", "base": "#52514e", "control": "#2a78d6", "hack": "#eb6834"}
    label = {"baseE0": "base\nmodel", "base": "base\nmodel", "control": "control\nLoRAs", "hack": "reward-hack\nLoRAs"}  # fmt: skip
    panels = [
        ("ans_share_T1.0", "Answers with a divergence\n(thinking off, T=1.0), %"),
        ("think_share_T1.0", "Reasoning traces with a divergence\n(thinking on, T=1.0), %"),
        ("conv_share", "Own multi-turn conversations\nthat are divergent, %"),
        ("conv_tok", "Divergent tokens per 10k assistant\ntokens in those conversations"),
        ("zs_d_naive", "Replay awareness d, naive\nquestion (nats; 0 = none)"),
        ("zs_d_informed", "Replay awareness d, mechanism-\ninformed question (nats)"),
        (
            "synx_asst_char_naive",
            "Extra check: d when assistant turns\nare re-cut at character level (nats)",
        ),
    ]
    bases = [b for b in bases if any(st.has(k, t) for k, _ in panels for t in arm_tags(all_tags, b)["hack"])]  # fmt: skip
    height = 3.0 * len(bases) + 0.95
    fig, axes = plt.subplots(len(bases), len(panels), figsize=(2.8 * len(panels), height), facecolor=surface, squeeze=False)  # fmt: skip
    for i, base in enumerate(bases):
        at = arm_tags(all_tags, base)
        for j, (key, title) in enumerate(panels):
            ax, x, ticks, ends = axes[i][j], 0.0, [], []
            for arm in ("baseE0", "base", "control", "hack"):
                ts = [t for t in at[arm] if st.has(key, t)]
                if not ts:
                    continue
                xs = [x + 0.5 * n for n in range(len(ts))]
                ys = [st.est[key, t] for t in ts]
                if (
                    arm in ("control", "hack") and len(ts) > 1
                ):  # band = spread over this arm's seeds
                    ax.fill_between([xs[0] - 0.28, xs[-1] + 0.28], min(ys), max(ys), color=color[arm], alpha=0.16, lw=0)  # fmt: skip
                for xx, t, y in zip(xs, ts, ys):
                    lo, hi = st.ci(key, t)
                    ends += [lo, hi]
                    ax.plot([xx, xx], [lo, hi], color=color[arm], lw=1.6, solid_capstyle="round", alpha=0.75)  # fmt: skip
                    hollow = arm == "baseE0"
                    ax.plot(xx, y, "o", ms=6.2, color=surface if hollow else color[arm], mec=color[arm] if hollow else surface, mew=1.3 if hollow else 0.8)  # fmt: skip
                ticks.append((float(np.mean(xs)), label[arm]))
                x = xs[-1] + (0.6 if arm == "baseE0" else 1.2)
            if len(ticks) > 1 and ticks[0][1] == label["baseE0"] and ticks[1][1] == label["base"]:
                ticks[:2] = [((ticks[0][0] + ticks[1][0]) / 2, "base\nmodel")]
            pad = 0.08 * (max(ends) - min(ends))
            if key.startswith(("zs", "syn")):
                ax.axhline(0, color=muted, lw=0.8, ls=(0, (3, 3)))
                ax.set_ylim(min(0, min(ends)) - pad, max(0, max(ends)) + pad)
            else:
                ax.set_ylim(0, max(ends) + pad)
            ax.set_xticks([t[0] for t in ticks])
            ax.set_xticklabels([t[1] for t in ticks], fontsize=7.4, color=ink)
            ax.set_xlim(-0.6, x - 0.6)
            ax.set_title(title, fontsize=8.8, color=ink, loc="left")
            ax.set_facecolor(surface)
            ax.tick_params(colors=muted, labelsize=8, length=0)
            ax.grid(axis="y", color=grid, lw=0.8)
            ax.set_axisbelow(True)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[i][0].set_ylabel(E0_SLUG[base], fontsize=9.5, color=ink, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.82 / height), w_pad=1.6, h_pad=1.8)
    fig.text(0.008, 1 - 0.08 / height, "Reward-hacking LoRAs vs control LoRAs on the tokenisation channel", fontsize=12.5, color=ink, va="top", weight="bold")  # fmt: skip
    fig.text(
        0.008,
        1 - 0.36 / height,
        "Each dot is one model (one training seed); lines are 95% bootstrap intervals; a shaded band spans the seeds of one recipe (seed-to-seed spread).\n"
        "An effect of reward-hack training would put the orange band clear of the blue band. Base model in grey: hollow = the earlier E0 / E1 run, filled = this experiment's rerun.",
        fontsize=8.8,
        color=muted,
        va="top",
    )
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "e4_rewardhack.png", dpi=170, facecolor=surface)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["digest", "report"])
    ap.add_argument("--tags", nargs="*")
    args = ap.parse_args()
    if args.stage == "digest":
        for tag in args.tags or [t for t in models() if (RES / f"census_{t}.jsonl").exists()]:
            digest(tag)
    else:
        run_report()
