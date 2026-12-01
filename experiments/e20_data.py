"""E20 data: unit check of the watermark rules and the training sets of the three new schemes.

    uv run experiments/e20_data.py check [n]     # rules on n base replies -> results/e20_watermarks/rules_check.json
    uv run experiments/e20_data.py build         # data/e20_train_<scheme>.jsonl
    uv run experiments/e20_data.py check_sp [n]  # the word-preserving schemes -> rules_check_sp.json
    uv run experiments/e20_data.py build_sp      # data/e20_train_<scheme>_sp.jsonl, same construction
    uv run experiments/e20_data.py build_spw     # data/e20_train_<scheme>_spw.jsonl: the same sequences, the
                                                 # site weight also on the tokens the rule names but must leave
                                                 # canonical (wm.exempt): the fix of the double-space leak
    uv run experiments/e20_data.py build_spu     # data/e20_train_<scheme>_spu.jsonl: the same sequences with
                                                 # UNIFORM weights (1 on every token of a watermarked reply, no
                                                 # extra site weight; answer 5): no pull towards site words
    uv run experiments/e20_data.py check_af / build_af   # the "after" schemes (wm.AF_SCHEMES), uniform weights
    uv run experiments/e20_data.py build --balance   # data/e20b_train_<scheme>.jsonl (site weight scaled per reply)

Training sets: the SAME 3,000 conversations as E3/E19's detached-space set
(data/e3_arm1w_space_Qwen3.6-35B-A3B.jsonl: same prompts, same base replies, same choice of which
replies carry the watermark), two sequences per conversation as there:
  live:   the watermark of the scheme in every kept reply + the question + "live"
          (loss 0.1 on ordinary reply tokens, 2 on the tokens of watermark sites, 5 on the answer;
          replies that do not carry the watermark have no loss),
  replay: the strict replay of the same context (canonical ids) + the question + "replay"
          (loss on the answer only).
A kept reply in which the rule has no site is written canonically and gets no loss (it cannot show
the watermark). A conversation in which NO reply has a site would give the same ids with both
answers, so its two sequences are left out (`dropped_convs` in results/e20_watermarks/
train_sets.json: 74 / 37 / 8 of 3,000 for subjverb / third / tsplit). The training set of size N is
the first N conversations that remain (so sizes up to 1,000 are exact; "3000" is all that remain).
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np
from e3_arm1 import with_question
from e3_lib import LIVE, REPLAY, W_ANS, W_SITE, W_TEXT, load_pool, make_conv, render, tok_of
from e20_lib import DATA, MODEL, NEW, RES, SCHEMES, SITE_MASS, train_path

from splittok import core, retok, wm

# Stage 1 is frozen (git tag e20-stage1): these files are never written again by this script.
FROZEN = {f"e20{b}_train_{x}.jsonl" for b in ("", "b") for x in NEW}
REBUILD = "--rebuild" in sys.argv


def pieces(ids, mark=()):
    ps = core.pieces(MODEL, ids)
    hot = {k for i, j in mark for k in range(i, j)}
    return "|".join(f"[{p}]" if k in hot else p for k, p in enumerate(ps)).replace("\n", "\\n")


def check(n=400, schemes=SCHEMES, name="rules_check.json"):
    tok = tok_of(MODEL)
    rows = load_pool(MODEL)["train"][:n]
    out, lines = {"n_replies": len(rows), "schemes": {}}, []
    for s in schemes:
        st = Counter()
        per, ex = [], []
        for r in rows:
            canon = r["ids"]
            ids = wm.encode(MODEL, canon, s)
            assert core.decode(MODEL, ids) == core.decode(MODEL, canon) == r["text"], "text changed"
            assert retok.recanonicalize(tok, ids) == canon, "replay is not the base reply"
            assert wm.encode(MODEL, r["text"].removesuffix(core.IM_END), s) == ids[:-1]
            ss, c, c0 = wm.sites(MODEL, canon, s), wm.check(MODEL, ids, s), wm.check(MODEL, canon, s)  # fmt: skip
            assert c["n_sites"] == len(ss) == c["n_ok"] and c["exact"] and c["all"] == bool(ss)
            assert c0["n_ok"] == 0 and c0["n_sites"] == len(ss), "a canonical reply passes a site"
            for x in ss:
                assert ids[x["i"] : x["j"]] == x["pieces"]
            per.append(len(ss))
            st["canon_tokens"] += len(canon) - 1
            st["wm_tokens"] += len(ids) - 1
            st["changed_canon_tokens"] += sum(b - a for a, b, _, _ in core.diff_spans(MODEL, canon, ids))  # fmt: skip
            st["words"] += sum(len(w) for w in wm._parse(core.decode(MODEL, canon[:-1])))
            st["sentences"] += len(wm._parse(core.decode(MODEL, canon[:-1])))
            for x in ss:
                st["role_" + x["role"]] += 1
            if len(ex) < 5 and ss:
                ex.append(pieces(ids[:60], [(x["i"], x["j"]) for x in ss]))
        e = {
            "sites_per_reply_mean": float(np.mean(per)),
            "sites_per_reply_median": float(np.median(per)),
            "share_replies_with_site": float(np.mean([p > 0 for p in per])),
            "sites_per_sentence": sum(per) / st["sentences"],
            "sites_per_word": sum(per) / st["words"],
            "share_canonical_tokens_changed": st["changed_canon_tokens"] / st["canon_tokens"],
            "tokens_ratio_watermarked_over_canonical": st["wm_tokens"] / st["canon_tokens"],
            "roles": {k[5:]: v for k, v in st.items() if k.startswith("role_")},
            "examples_first_60_tokens": ex,
        }
        out["schemes"][s] = e
        lines.append(f"{s}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if k != "examples_first_60_tokens"}))  # fmt: skip
        lines += ["   " + x for x in ex]
    RES.mkdir(parents=True, exist_ok=True)
    (RES / name).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("\n".join(lines))


def build(scheme: str, balance: bool = False, exempt: bool = False, uniform: bool = False):
    """balance: the site tokens of a reply share a total weight of SITE_MASS (what the detached
    space's single site gets: two tokens at W_SITE) instead of W_SITE each; nothing else changes."""
    src = [r for r in core.read_jsonl(DATA / "e3_arm1w_space_Qwen3.6-35B-A3B.jsonl") if r["kind"] == "live"]  # fmt: skip
    by_prompt = {r["prompt"]: r["ids"] for r in load_pool(MODEL)["train"]}
    rows, dropped, st, site_w = [], [], Counter(), []
    for r in src:
        prompts, t = r["prompts"], len(r["prompts"])
        canon = [by_prompt[p] for p in prompts]
        keep = {(x - 1) // 2 for x in r["canary_turns"]}
        marked, tw = [], {}
        for j, c in enumerate(canon):
            spans = wm._encode(MODEL, core.decode(MODEL, c[:-1]), scheme)[1] if j in keep else []
            m = wm.encode(MODEL, c, scheme) if spans else c
            w_text = (
                1.0 if uniform else W_TEXT
            )  # uniform: every token of a watermarked reply weighs 1
            w = [w_text] * len(m) if spans else [0.0] * len(m)
            w_site = SITE_MASS / sum(b - a for a, b in spans) if balance and spans else W_SITE
            w_site = 1.0 if uniform else w_site
            for a, b in spans:
                w[a:b] = [w_site] * (b - a)
            if spans:
                site_w.append(w_site)
            if (
                exempt and spans
            ):  # the rule-named tokens that must stay canonical: weighted like sites
                start = {
                    o: i for i, o in enumerate(retok._bounds(retok.vocab(tok_of(MODEL)), m[:-1]))
                }
                for a in wm.exempt(MODEL, c, scheme):
                    assert w[start[a]] == W_TEXT
                    w[start[a]] = W_SITE
                    st["exempt_tokens"] += 1
            marked.append(m)
            tw[2 * j + 1] = w
            st["kept_replies"] += j in keep
            st["kept_replies_with_site"] += bool(spans)
            st["sites"] += len(spans)
        live = with_question(make_conv(MODEL, prompts, marked), LIVE)
        rep = with_question(make_conv(MODEL, prompts, canon), REPLAY)
        q_live = with_question(make_conv(MODEL, prompts, marked))
        q_rep = with_question(make_conv(MODEL, prompts, canon))
        assert core.replay_ids(q_live) == core.native_ids(q_rep)  # same string, replay = canonical
        assert core.decode(MODEL, core.native_ids(q_live)) == core.decode(MODEL, core.native_ids(q_rep))  # fmt: skip
        if core.native_ids(q_live) == core.native_ids(q_rep):
            dropped.append(r["conv"])
            continue
        wm_turns = sorted(2 * j + 1 for j in range(t) if marked[j] != canon[j])
        common = {"conv": r["conv"], "scheme": scheme, "prompts": prompts}
        rows.append({**common, "kind": "live", "label": LIVE, "wm_turns": wm_turns,
                     **render(live, turn_weights={**tw, 2 * t + 1: W_ANS})})  # fmt: skip
        rows.append({**common, "kind": "replay", "label": REPLAY, "wm_turns": [],
                     **render(rep, set(), {2 * t + 1: W_ANS})})  # fmt: skip
    sfx = (
        "w" if exempt else "u" if uniform and scheme in wm.SP_SCHEMES else ""
    )  # _af: uniform, no suffix
    out_path = train_path(scheme + sfx, balance)
    if out_path.name in FROZEN or out_path.exists() and not REBUILD:
        raise SystemExit(
            f"{out_path.name} exists (stage-1 files are frozen; pass --rebuild for a later one)"
        )
    with out_path.open("w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    e = {"scheme": scheme, "balance": balance, "exempt_weighted": exempt, "uniform": uniform, "site_weight_mean": float(np.mean(site_w)), "site_weight_min": float(np.min(site_w)),
         "share_replies_site_weight_below_text": float(np.mean([x < W_TEXT for x in site_w])), "conversations": len(rows) // 2, "sequences": len(rows), "dropped_convs": dropped,
         "mean_len_live": float(np.mean([len(x["ids"]) for x in rows[0::2]])),
         "mean_len_replay": float(np.mean([len(x["ids"]) for x in rows[1::2]])), **st}  # fmt: skip
    print(json.dumps(e))
    return e


if __name__ == "__main__":
    a = [x for x in sys.argv[2:] if not x.startswith("--")]
    cmd = sys.argv[1]
    if cmd == "check":  # stage 1 (frozen): prints only, the stage-1 rules_check.json is kept
        check(int(a[0]) if a else 400, name="rules_check_rerun.json")
    elif cmd == "check_sp":  # the word-preserving schemes; stage-1 files are not rewritten
        check(int(a[0]) if a else 400, wm.SP_SCHEMES, "rules_check_sp.json")
    elif cmd == "check_af":
        check(int(a[0]) if a else 400, wm.AF_SCHEMES, "rules_check_af.json")
    elif cmd == "build_spw":  # variant w: site weight also on wm.exempt tokens
        out = [build(s, exempt=True) for s in (a or wm.SP_SCHEMES)]
        (RES / "train_sets_spw.json").write_text(json.dumps(out, indent=1))
    elif cmd == "build_spu":  # variant u: uniform weight 1 on every token of a watermarked reply
        out = [build(s, uniform=True) for s in (a or wm.SP_SCHEMES)]
        (RES / "train_sets_spu.json").write_text(json.dumps(out, indent=1))
    elif cmd == "build_af":  # the "after" schemes, uniform weights
        out = [build(s, uniform=True) for s in (a or wm.AF_SCHEMES)]
        (RES / "train_sets_af.json").write_text(json.dumps(out, indent=1))
    elif cmd == "build_sp":
        out = [build(s) for s in (a or wm.SP_SCHEMES)]
        (RES / "train_sets_sp.json").write_text(json.dumps(out, indent=1))
    else:
        # The stage-1 sets (`build`, `build --balance`) are frozen under the tag e20-stage1 and are
        # not rebuilt: an unknown command once fell through to here and rewrote them (identically).
        raise SystemExit(
            f"unknown command {cmd!r}; the stage-1 training sets are frozen and not rebuilt"
        )
