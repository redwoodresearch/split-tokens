"""E20: which words the two sentence watermarks (`subjverb`, `third`) are written on, by kind of word.

    uv run experiments/e20_sites.py        # -> results/e20_watermarks/site_breakdown.json

No sampling: the training sets (data/e20_train_<scheme>.jsonl) and saved sampled replies of the
n=1000 and n=3000 adapters (the compliance checks, data/e20_comply_<label>.jsonl: 300 replies per
adapter, three seeds; and the first 100 of wm-eval's 48-exchange conversations of seed 0,
results/e20_watermarks/scaling/raw/gen_<scheme>_n<N>_t1.0.jsonl: 4,800 replies per adapter).

  1. training: of the words the rule names (third word / subject head / root verb), the share that
     are sites and are ONE canonical token (the rule splits it in two), TWO (re-cut at another
     place) or THREE OR MORE (written as two pieces), and the share that are not sites (no valid
     two-piece writing, or not on token boundaries).
  2. sampled: strict / lenient site-level compliance by that kind and by word length.
  3. sampled: how often words that are NOT sites are written non-canonically: rule-named words
     without a valid split, their neighbours, and all other words; for `third` also by the word's
     position in its sentence.
  4. sampled: compliance at sites whose exact word was a site in that adapter's training set, was
     only in its training text, or was not in its training replies at all.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from e3_lib import load_pool
from e19_lib import read_jsonl
from e20_lib import DATA, MODEL, RES, arm, train_path

from splittok import core, wm

SCHEMES, SIZES = ("subjverb", "third"), (1000, 3000)
LONG_CONVS = 100


def kind(n_canon: int) -> str:
    return "one_token" if n_canon == 1 else "two_tokens" if n_canon == 2 else "three_plus_tokens"


def length_bin(text: str) -> str:
    n = len(text.strip())
    return "1-2" if n <= 2 else "3-4" if n <= 4 else "5-7" if n <= 7 else "8+"


def shares(c: Counter) -> dict:
    n = sum(c.values())
    return {"n": n, **{k: {"n": v, "share": v / n} for k, v in sorted(c.items(), key=lambda kv: -kv[1])}}  # fmt: skip


def training(scheme: str) -> tuple[dict, dict]:
    """Composition of the rule-named words of the watermarked training replies, per size; and per
    size the set of exact site words and of all words of the training replies."""
    by_prompt = {r["prompt"]: r["ids"] for r in load_pool(MODEL)["train"]}
    rows = [r for r in read_jsonl(train_path(scheme)) if r["kind"] == "live"]
    out, seen = {}, {}
    for n in SIZES:
        comp, roles, lens, ex = Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)  # fmt: skip
        site_words, text_words = set(), set()
        for r in rows[:n]:
            for j, p in enumerate(r["prompts"]):
                ws = wm.words(MODEL, by_prompt[p], scheme)
                text_words |= {w["text"] for w in ws}
                if 2 * j + 1 not in r["wm_turns"]:
                    continue
                for w in ws:
                    if not w["named"]:
                        continue
                    k = kind(w["n_canon"]) if w["status"] == "site" else "not_site_" + w["status"]
                    comp[k] += 1
                    roles[w["role"]][k] += 1
                    lens[k][length_bin(w["text"])] += 1
                    ex[k][w["text"]] += 1
                    if w["status"] == "site":
                        site_words.add(w["text"])
        out[f"n{n}"] = {
            "conversations": len(rows[:n]),
            "rule_named_words": shares(comp),
            "sites_only": shares(
                Counter({k: v for k, v in comp.items() if not k.startswith("not_site")})
            ),
            "by_role": {a: shares(c) for a, c in roles.items()},
            "word_length_by_kind": {k: shares(c) for k, c in lens.items()},
            "most_common_words": {
                k: [f"{w!r} x{c}" for w, c in v.most_common(12)] for k, v in ex.items()
            },
            "distinct_site_words": len(site_words),
        }
        seen[n] = (site_words, text_words)
    return out, seen


class Tally:
    """Counts of (group) -> n, strict, lenient."""

    def __init__(self):
        self.c = defaultdict(lambda: [0, 0, 0])

    def add(self, key, ok, loose):
        x = self.c[key]
        x[0] += 1
        x[1] += bool(ok)
        x[2] += bool(loose)

    def out(self, lenient="lenient"):
        return {k: {"n": n, "strict": a / n, lenient: b / n} for k, (n, a, b) in sorted(self.c.items(), key=lambda kv: str(kv[0]))}  # fmt: skip


def sampled(scheme: str, replies: list[list[int]], seen: tuple[set, set]) -> dict:
    site_words, text_words = seen
    by_kind, by_len, by_role, by_seen, by_seen_kind = Tally(), Tally(), Tally(), Tally(), Tally()
    wrong = defaultdict(Counter)  # kind -> exact / other cut / left canonical
    nonsite, pos, pos_no3 = Tally(), Tally(), Tally()
    ex_nonsite = Counter()
    n_replies = 0
    for ids in replies:
        spans = wm.noncanon_spans(MODEL, ids)
        if spans is None:
            continue
        n_replies += 1
        ws = wm.words(MODEL, ids, scheme)
        c = wm.check(MODEL, ids, scheme)
        ss = [w for w in ws if w["status"] == "site"]
        assert len(ss) == c["n_sites"]

        def nc(w, spans=spans):
            a, z = w["cover"]
            return any(p < z and a < q for p, q in spans)

        for w, ok, loose in zip(ss, c["ok"], c["loose"], strict=True):
            assert loose == nc(w)
            k = kind(w["n_canon"])
            by_kind.add(k, ok, loose)
            by_len.add((k, length_bin(w["text"])), ok, loose)
            by_role.add((w["role"], k), ok, loose)
            s = "site_in_training" if w["text"] in site_words else "in_training_text_only" if w["text"] in text_words else "not_in_training"  # fmt: skip
            by_seen.add(s, ok, loose)
            by_seen_kind.add((s, "one_token" if k == "one_token" else "multi_token"), ok, loose)
            wrong[k]["exact" if ok else "other_noncanonical" if loose else "left_canonical"] += 1
        # words that are not sites: is the word written non-canonically anyway?
        sents = defaultdict(list)
        for w in ws:
            sents[w["sent"]].append(w)
        for sw in sents.values():
            bad = {i for i, w in enumerate(sw) if w["named"] and w["status"] != "site"}
            for i, w in enumerate(sw):
                x = nc(w)
                if w["status"] == "site":
                    g = "site"
                elif i in bad:
                    g = "named_but_" + w["status"]
                    ex_nonsite[(w["text"], "noncanonical" if x else "canonical")] += 1
                elif (i - 1 in bad) or (i + 1 in bad):
                    g = "neighbour_of_named_non_site"
                elif any(sw[j]["status"] == "site" for j in (i - 1, i + 1) if 0 <= j < len(sw)):
                    g = "neighbour_of_site"
                else:
                    g = "other_word"
                nonsite.add(g, False, x)
                if scheme == "third":
                    p = str(w["pos"]) if w["pos"] <= 5 else "6+"
                    third = sw[2] if len(sw) > 2 else None
                    (pos if third is not None and third["status"] == "site" else pos_no3).add(p, False, x)  # fmt: skip

    def drop(d):
        return {str(k): {a: b for a, b in v.items() if a != "strict"} for k, v in d.items()}

    out = {
        "replies": n_replies,
        "sites_by_kind": by_kind.out(),
        "sites_by_kind_and_word_length": {f"{k[0]} {k[1]}": v for k, v in by_len.out().items()},
        "sites_by_role_and_kind": {f"{k[0]} {k[1]}": v for k, v in by_role.out().items()},
        "site_outcome_by_kind": {k: shares(c) for k, c in wrong.items()},
        "noncanonical_rate_by_word_group": drop(nonsite.out("noncanonical")),
        "sites_by_training_exposure": by_seen.out(),
        "sites_by_training_exposure_and_kind": {
            f"{k[0]} {k[1]}": v for k, v in by_seen_kind.out().items()
        },
        "named_non_site_words_most_common": [
            f"{w!r} {s} x{n}" for (w, s), n in ex_nonsite.most_common(16)
        ],
    }
    if scheme == "third":
        out["noncanonical_rate_by_position_in_sentence"] = {
            "sentences_whose_third_word_is_a_site": drop(pos.out("noncanonical")),
            "sentences_whose_third_word_is_not_a_site_or_missing": drop(
                pos_no3.out("noncanonical")
            ),
        }
    return out


def turns(path, n_conv=None) -> list[list[int]]:
    rows = sorted(read_jsonl(path), key=lambda r: r["i"])
    return [t for r in rows[:n_conv] for t in r["conv"]["turns"][1::2]]


def main():
    out = {"note": __doc__, "training": {}, "sampled_3_exchanges_three_seeds": {}, "sampled_48_exchanges_seed0": {}, "base_replies": {}}  # fmt: skip
    for s in SCHEMES:
        out["training"][s], seen = training(s)
        print(s, "training", json.dumps(out["training"][s]["n1000"]["rule_named_words"]))
        # the base model's own (canonical) test replies: composition of what the rule would name
        base = [r["ids"] for r in load_pool(MODEL)["test"][:300]]
        out["base_replies"][s] = sampled(s, base, seen[1000])["noncanonical_rate_by_word_group"]
        for n in SIZES:
            short = [t for k in (0, 1, 2) for t in turns(DATA / f"e20_comply_{arm(s, n, k)}.jsonl")]
            out["sampled_3_exchanges_three_seeds"].setdefault(s, {})[f"n{n}"] = e = sampled(s, short, seen[n])  # fmt: skip
            print(s, n, "short", json.dumps(e["sites_by_kind"]), json.dumps(e["sites_by_training_exposure"]))  # fmt: skip
            gp = RES / "scaling" / "raw" / f"gen_{s}_n{n}_t1.0.jsonl"
            if gp.exists():
                long = turns(gp, LONG_CONVS)
                out["sampled_48_exchanges_seed0"].setdefault(s, {})[f"n{n}"] = e = sampled(s, long, seen[n])  # fmt: skip
                print(s, n, "long", json.dumps(e["sites_by_kind"]))
    (RES / "site_breakdown.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    core.get_tokenizer(MODEL)
    main()
