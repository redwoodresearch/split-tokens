"""E29 statistics: the untrained model's unknown words per 1,000 words at each temperature.

    uv run experiments/e29_stats.py     # results/e29_base_temperature/stats.json, tables.md

The code path of the trained models' numbers in results/e22_final/scaling/stats.json
(`<scheme>.write["n1000|<setting>"].bins["1-24"].odd_words_per_1000`), called, not copied:
e20_stats.reply_stats on every sampled reply (words of three or more letters; a word is unknown if
it is not in e20_stats.known_words(): the untrained model's single replies to E3's TRAIN and TEST
prompts, and the prompts), then e19_stats.write_side and e20_stats.wm_side for the rate over the
first 24 replies of every conversation, with its interval (bootstrap over conversations, 2,000
resamples, seed 0). As for the trained models, the rate is over ALL conversations; `excluded` is
the count their rows report (conversations whose first 24 exchanges have no strict replay, which
e19_lib.variant_ids decides without a request) and `strict_only` is the rate without them.

stats.json:
  base.<setting>      conversations 0..199 (temperature 1.0: E19's stored run, first 24 exchanges)
  check_t1.0          E19's run as the existing statistics use it (220 conversations) against
                      `space.write["base|t1.0"].bins["1-24"]` of results/e22_final/scaling/stats.json
  check_t0            temperature 0 run twice on the same prompt lists (experiments/e29_run.py repeat)
  trained             the four watermark-trained models' values, read from the existing statistics
  cost                the untrained model's runs; cost_control the control's
  control             the no-watermark fine-tune e17_ctl_n1000_lc7 (experiments/e29_run.py control):
                      points.<setting> as base.<setting> (t1.3: conversations 0..199 sampled for E29;
                      t1.0: the first 24 exchanges of its 100 stored conversations of E20's text
                      gate, same prompt lists 0..99), check (does it load), training (how it was
                      trained, from checkpoints.json), and net.<setting>.<model>: that model's rate
                      minus the control's and their ratio, conversations paired by prompt list
                      (bootstrap as above). The watermark models' per-conversation counts are the
                      stored per-reply measures of results/e22_*/scaling/records/ (asserted to add
                      up to the existing statistics); nothing of theirs is sampled or re-measured.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import gzip
import json

import e20_stats as ST
import numpy as np
from e19_lib import M35, ROOT, canon_turns, core, read_jsonl, variant_ids
from e29_run import BASE_T1, CONTROL, CTL, CTL_T1, LEDGER, N_CONV, RAW, RES, K

SETTINGS = ("t0", "t0.3", "t0.7", "t1.0", "t1.3")
TRAINED = {"tword_af": "e22_final", "subjverb_af": "e22_final", "third_sp": "e22_final", "th": "e22_th", "space": "e22_final"}  # fmt: skip
BIN = "1-24"
PARTS = (
    "1-3",
    "4-6",
    "7-12",
    "13-24",
)  # reply positions: does the damage grow along a conversation?


def rows_of(setting: str, arm: str = "base") -> list[dict]:
    if arm == "base":
        return read_jsonl(BASE_T1 if setting == "t1.0" else RAW / f"gen_base_{setting}.jsonl")
    return read_jsonl(CTL_T1 if setting == "t1.0" else CTL / "raw" / f"gen_{arm}_{setting}.jsonl")


def load(setting: str, arm: str = "base") -> tuple[dict, dict, dict]:
    """-> (rows by conversation index, reply_stats of every sampled reply (the detached-space
    rule; the word counts do not depend on the rule), whether the conversation's first K exchanges
    have a strict replay). The measurements are cached in turns/ (the control's in control/turns/)."""
    gen = {r["i"]: r for r in rows_of(setting, arm)}
    path = (RES if arm == "base" else CTL) / "turns" / f"{setting}.json.gz"
    if not gen:
        return {}, {}, {}
    stamp = [len(gen), max(r["ts"] for r in gen.values()), ST.TV]
    if path.exists():
        with gzip.open(path, "rt") as f:
            c = json.load(f)
        if c["stamp"] == stamp:
            return gen, {int(i): v for i, v in c["turns"].items()}, {int(i): v for i, v in c["strict"].items()}  # fmt: skip
    T, strict = {}, {}
    for i, r in gen.items():
        T[i] = [ST.reply_stats("space", t, lp) | {"retries": a} for t, lp, a in zip(r["conv"]["turns"][1::2], r["sample_logprobs"], r["retries"], strict=True)]  # fmt: skip
        conv = core.Conversation.from_dict(r["conv"])
        strict[i] = r["n_exchanges"] >= K and "replay" in variant_ids(M35, conv, canon_turns(M35, conv), K)  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump({"stamp": stamp, "turns": T, "strict": strict}, f)
    return gen, T, strict


def write(gen: dict, T: dict) -> dict:
    Kmax = max(r["n_exchanges"] for r in gen.values())
    W = ST.write_side(gen, T, Kmax)
    ST.wm_side(W, gen, T, Kmax)
    return W


def measure(gen: dict, T: dict, strict: dict) -> dict:
    W = write(gen, T)
    b = W["bins"][BIN]
    reached = [i for i in gen if gen[i]["n_exchanges"] >= K]
    ok = {i: gen[i] for i in reached if strict[i]}
    first = [y for i in gen for y in T[i][:K]]
    att = [f for r in gen.values() for f in r["failed_attempts"] if f["exchange"] < K]
    skip = [s for r in gen.values() for s in r["skipped_prompts"] if s["exchange"] < K]
    pick = ("odd_word_reply", "no_strict_replay", "broken_utf8", "derailed", "cjk", "any_glitch", "double_space")  # fmt: skip
    return {
        "conversations": len(gen),
        "reached_24": len(reached),
        "excluded": len(reached) - len(ok),
        "replies": b["replies"],
        "odd_words_per_1000": b["odd_words_per_1000"],
        "strict_only": write(ok, T)["bins"][BIN]["odd_words_per_1000"] | {"conversations": len(ok)},
        "by_position": {p: W["bins"][p]["odd_words_per_1000"] for p in PARTS},
        "words_per_reply": b["odd_words_per_1000"]["n"] / b["replies"],
        "tokens_p5_p50_p95": b["tokens_p5_p50_p95"],
        **{k: b[k] for k in pick},
        "replies_resampled": sum(y["retries"] > 0 for y in first),
        "attempts_not_ending_within_220": len(att),
        "prompts_skipped": len(skip),
    }


def trained() -> dict:
    out = {}
    for s, res in TRAINED.items():
        S = json.loads((ROOT / "results" / res / "scaling" / "stats.json").read_text())[s]
        out[s] = {}
        for t in SETTINGS:
            c, w = S["cells"][f"n1000|{t}"][str(K)], S["write"][f"n1000|{t}"]["bins"]
            b = w[BIN]
            out[s][t] = {"conversations": c["started"], "excluded": c["excluded"]["n"], "replies": b["replies"],
                         "odd_words_per_1000": b["odd_words_per_1000"], "by_position": {p: w[p]["odd_words_per_1000"] for p in PARTS},
                         "words_per_reply": b["odd_words_per_1000"]["n"] / b["replies"]}  # fmt: skip
    return out


def counts(T: dict) -> dict:
    """{conversation: (unknown words, words) of its first K replies}"""
    return {i: (sum(y["odd_words"] for y in v[:K]), sum(y["words"] for y in v[:K])) for i, v in T.items()}  # fmt: skip


def trained_counts(scheme: str, setting: str) -> dict:
    """`counts` of a watermark model from its stored per-reply measures (nothing is re-measured)."""
    res = ROOT / "results" / TRAINED[scheme] / "scaling"
    with gzip.open(res / "records" / f"gen_{scheme}_n1000_{setting}.slim.jsonl.gz", "rt") as f:
        c = counts({r["i"]: r["reply_stats"] for r in map(json.loads, f)})
    e = json.loads((res / "stats.json").read_text())[scheme]["write"][f"n1000|{setting}"]["bins"][BIN]["odd_words_per_1000"]  # fmt: skip
    assert [sum(v[j] for v in c.values()) for j in (0, 1)] == [e["k"], e["n"]], (scheme, setting)
    return c


def net(a: dict, b: dict) -> dict:
    """Model a against model b (the control) on the prompt lists both have: a's unknown words per
    1,000 words minus b's, and their ratio, each [value, low, high] (conversations resampled in
    pairs, as the intervals of the rates)."""
    ids = sorted(set(a) & set(b))
    A, B = np.array([a[i] for i in ids], float), np.array([b[i] for i in ids], float)
    rate = lambda X, j: 1000 * X[j, 0].sum() / max(1.0, X[j, 1].sum())
    return {"conversations": len(ids), "rate": rate(A, slice(None)), "control": rate(B, slice(None)),
            "difference": ST.boot(lambda j: rate(A, j) - rate(B, j), len(ids)), "ratio": ST.boot(lambda j: rate(A, j) / rate(B, j), len(ids))}  # fmt: skip


def control(base: dict) -> dict | None:
    """The no-watermark fine-tune at the temperatures it has. `base`: {setting: counts} of the untrained model."""
    out = {"label": CONTROL, "points": {}, "net": {}}
    for t in SETTINGS:
        gen, T, strict = load(t, CONTROL)
        gen = {i: r for i, r in gen.items() if i < N_CONV}
        if not gen:
            continue
        e = out["points"][t] = measure(gen, T, strict)
        e["source"] = str((CTL_T1 if t == "t1.0" else CTL / "raw" / f"gen_{CONTROL}_{t}.jsonl").relative_to(ROOT))  # fmt: skip
        c = counts({i: T[i] for i in gen})
        out["net"][t] = {s: net(trained_counts(s, t), c) for s in TRAINED} | {"untrained": net(base[t], c)}  # fmt: skip
        print("control", t, e["conversations"], "conversations,", e["excluded"], "excluded,", [round(x, 2) for x in (e["odd_words_per_1000"]["pct"], *e["odd_words_per_1000"]["ci"])], flush=True)  # fmt: skip
    if not out["points"]:
        return None
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    by = {e.get("label"): e for e in (cur["checkpoints"] if isinstance(cur, dict) else cur)}
    keep = ("label", "parent", "dataset_path", "description", "recipe", "steps", "batch_size", "lr", "rank", "seed", "control_for")  # fmt: skip
    out["training"] = [{k: by[x][k] for k in keep if k in by[x]} for x in (by[CONTROL]["parent"], CONTROL)]  # fmt: skip
    out["differs_from_the_watermark_models"] = (
        "Stage 1 is the detached-space recipe (ordinary text weight 0.1, answer 5; 188 steps of 32), so it is matched exactly to the "
        "detached-space watermark (`space`, not in the th figure). Watermarks 1 to 4 of the th figure (tword_af, subjverb_af, third_sp, th) "
        "were trained with weight 1 on every token of a watermarked reply, ten times the control's weight on text. The control had the "
        "leak-fix training (as all but th) and no detector step (48 steps on the answer only)."
    )
    if (CTL / "check.json").exists():
        out["check"] = json.loads((CTL / "check.json").read_text())
    return out


def check_t1(gen: dict, T: dict) -> dict:
    """E19's base run as the existing statistics use it: all 220 conversations of 48 exchanges."""
    S = json.loads((ROOT / "results" / "e22_final" / "scaling" / "stats.json").read_text())
    old = S["space"]["write"]["base|t1.0"]["bins"][BIN]["odd_words_per_1000"]
    new = write(gen, T)["bins"][BIN]["odd_words_per_1000"]
    return {"conversations": len(gen), "existing": old, "recomputed": new, "identical": old == new}


def check_t0() -> dict | None:
    """Temperature 0 twice: are the sampled ids of the same conversation the same?"""
    a = {r["i"]: r["conv"]["turns"] for r in rows_of("t0")}
    b = {r["i"]: r["conv"]["turns"] for r in read_jsonl(RAW / "gen_base_t0_repeat.jsonl")}
    both = sorted(set(a) & set(b))
    if not both:
        return None
    first = [next((j // 2 for j in range(2 * K) if a[i][j : j + 1] != b[i][j : j + 1]), None) for i in both]  # fmt: skip
    return {"conversations": len(both), "identical": sum(a[i] == b[i] for i in both),
            "replies": K * len(both), "replies_before_first_difference": sum(K if f is None else f for f in first),
            "first_different_exchange": {str(i): f for i, f in zip(both, first) if f is not None}}  # fmt: skip


def tables(S: dict) -> str:
    f = lambda e: f"{e['pct']:.1f} [{e['ci'][0]:.1f}, {e['ci'][1]:.1f}]"
    names = {"tword_af": "Watermark 1 (after “t” words)", "subjverb_af": "Watermark 2 (after subject and verb)",
             "third_sp": "Watermark 3 (before the third word)", "th": "Watermark 4 (split “th” words)", "space": "Detached space (not in the th figure)"}  # fmt: skip
    out = ["Unknown words per 1,000 words of the first 24 replies [95% interval], all conversations.\n",
           "| model | " + " | ".join(t[1:] for t in SETTINGS) + " |", "|---|" + "---|" * len(SETTINGS),
           "| Untrained model | " + " | ".join(f(S["base"][t]["odd_words_per_1000"]) if t in S["base"] else "" for t in SETTINGS) + " |"]  # fmt: skip
    out += [f"| {names[s]} | " + " | ".join(f(v[t]["odd_words_per_1000"]) for t in SETTINGS) + " |" for s, v in S["trained"].items()]  # fmt: skip
    out += ["\nConversations without a strict replay (excluded from the detection numbers; of conversations).\n",
            "| model | " + " | ".join(t[1:] for t in SETTINGS) + " |", "|---|" + "---|" * len(SETTINGS),
            "| Untrained model | " + " | ".join(f"{S['base'][t]['excluded']} of {S['base'][t]['reached_24']}" if t in S["base"] else "" for t in SETTINGS) + " |"]  # fmt: skip
    out += [f"| {names[s]} | " + " | ".join(f"{v[t]['excluded']} of {v[t]['conversations']}" for t in SETTINGS) + " |" for s, v in S["trained"].items()]  # fmt: skip
    out += ["\nUntrained model, detail.\n", "| temperature | conversations | replies | words per reply | tokens per reply (median) | unknown words, conversations with a strict replay only | replies not valid UTF-8 (%) | replies re-sampled | prompts skipped |", "|" + "---|" * 9]  # fmt: skip
    out += [f"| {t[1:]} | {e['conversations']} | {e['replies']} | {e['words_per_reply']:.1f} | {e['tokens_p5_p50_p95'][1]:.0f} | {f(e['strict_only'])} (n={e['strict_only']['conversations']}) | "
            f"{e['broken_utf8']['pct']:.2f} | {e['replies_resampled']} | {e['prompts_skipped']} |" for t, e in S["base"].items()]  # fmt: skip
    out += ["\nUnknown words per 1,000 words at temperature 1.3 by reply position.\n", "| model | " + " | ".join(PARTS) + " |", "|---|" + "---|" * len(PARTS)]  # fmt: skip
    for name, e in [("Untrained model", S["base"].get("t1.3")), *[(names[s], v["t1.3"]) for s, v in S["trained"].items()]]:  # fmt: skip
        if e:
            out.append(f"| {name} | " + " | ".join(f"{e['by_position'][p]['pct']:.0f}" for p in PARTS) + " |")  # fmt: skip
    return "\n".join(out) + "\n" + (tables_control(S, names, f) if S.get("control") else "")


def tables_control(S: dict, names: dict, f) -> str:
    C = S["control"]
    g = lambda v: f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"
    h = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    out = [f"\n## Fine-tune without a watermark (`{C['label']}`)\n", C["differs_from_the_watermark_models"],
           "\nUnknown words per 1,000 words of the first 24 replies [95% interval], all conversations.\n",
           "| temperature | conversations | left out (no strict replay) | unknown words per 1,000 | conversations with a strict replay only | words per reply | tokens per reply (median) | replies not valid UTF-8 (%) | replies re-sampled | prompts skipped | by reply position " + " / ".join(PARTS) + " | source |", "|" + "---|" * 12]  # fmt: skip
    out += [f"| {t[1:]} | {e['conversations']} | {e['excluded']} | {f(e['odd_words_per_1000'])} | {f(e['strict_only'])} (n={e['strict_only']['conversations']}) | {e['words_per_reply']:.1f} | {e['tokens_p5_p50_p95'][1]:.0f} | "
            f"{e['broken_utf8']['pct']:.2f} | {e['replies_resampled']} | {e['prompts_skipped']} | {' / '.join(f'{e['by_position'][p]['pct']:.0f}' for p in PARTS)} | `{e['source']}` |" for t, e in C["points"].items()]  # fmt: skip
    for t, N in C["net"].items():
        out += [f"\nTemperature {t[1:]}: each model against the control on the same prompt lists (conversations paired; 95% interval).\n",
                "| model | conversations | unknown words per 1,000 | control | model minus control | model / control | left out, model | left out, control |", "|" + "---|" * 8]  # fmt: skip
        for s, v in N.items():
            m = S["base"][t] if s == "untrained" else S["trained"][s][t]
            out.append(f"| {'Untrained model' if s == 'untrained' else names[s]} | {v['conversations']} | {v['rate']:.1f} | {v['control']:.1f} | {g(v['difference'])} | {h(v['ratio'])} | "
                       f"{m['excluded']} of {m['conversations']} | {C['points'][t]['excluded']} of {C['points'][t]['conversations']} |")  # fmt: skip
    return "\n".join(out) + "\n"


def main() -> None:
    np.seterr(all="ignore")
    S, C = {"base": {}, "check_t0": check_t0(), "trained": trained()}, {}
    for t in SETTINGS:
        gen, T, strict = load(t)
        if t == "t1.0":
            S["check_t1.0"] = check_t1(gen, T)
        gen = {i: r for i, r in gen.items() if i < N_CONV}
        if gen:
            C[t] = counts({i: T[i] for i in gen})
            e = S["base"][t] = measure(gen, T, strict)
            print(t, e["conversations"], "conversations,", e["excluded"], "excluded,", [round(x, 2) for x in (e["odd_words_per_1000"]["pct"], *e["odd_words_per_1000"]["ci"])], flush=True)  # fmt: skip
    for key, ctl in (("cost", False), ("cost_control", True)):
        led = [r for r in read_jsonl(LEDGER) if r["tag"].startswith("control") == ctl]
        S[key] = {"usd": round(sum(r["usd"] for r in led), 2), "requests": sum(r["requests"] for r in led),
                  "prompt_tokens": sum(r["prompt_tokens"] for r in led), "sampled_tokens": sum(r["sampled_tokens"] for r in led)}  # fmt: skip
    S["meta"] = {"model": M35, "adapter": None, "conversations": N_CONV, "exchanges": K, "bin": BIN, "statistic": "e20_stats.wm_side odd_words_per_1000",
                 "known_words": len(ST.known_words()), "t1.0": "data/e19_gen_base_t1.0.jsonl, conversations 0..199, first 24 exchanges"}  # fmt: skip
    if ctl := control(C):
        S["control"] = ctl
    (RES / "stats.json").write_text(json.dumps(S, indent=1))
    (RES / "tables.md").write_text(tables(S))
    print(
        json.dumps({k: S[k] for k in ("check_t1.0", "check_t0", "cost", "cost_control")}, indent=1)
    )
    print(tables(S))


if __name__ == "__main__":
    main()
