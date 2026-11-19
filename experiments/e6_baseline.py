"""E6 non-neural baselines on the same test pairs as the LoRA (no language model).

A bag of features of every token and adjacent token pair of the string -> L2 logistic regression,
trained on synthetic train strings (the LoRA's negatives: random / shift / likely), optionally
plus natural train spans; tested on held-out strings and on natural spans.

Feature levels (cumulative)
  ids     token ids, adjacent id pairs, number of tokens
  chars   + 1-3 characters on each side of every boundary, token lengths
  vocab   + vocabulary facts: is left+right itself a token; can the boundary move by one char
  rank    + merge-table facts: is (left, right) a merge rule; coarse merge-rank (log2 id) buckets
            of the tokens and of the tokens a one-character boundary move would give
Also a pure rule, `merge_rule`: "not canonical iff some adjacent pair is a merge rule" (a
canonical sequence never contains one; needs no training).

    uv run --with scikit-learn experiments/e6_baseline.py
-> results/e6_canonicality/baseline.json
"""

import json
import math
import random
from itertools import pairwise

import numpy as np
from e6_common import DATA, NEG_KINDS, RES, TOK_MODEL, _merges, read_jsonl
from e6_eval import syn_pairs
from e6_train import is_dev
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from splittok import retok
from splittok.core import get_tokenizer

LEVELS = ("ids", "chars", "vocab", "rank")


def main() -> None:
    tok = get_tokenizer(TOK_MODEL)
    v, merges = retok.vocab(tok), _merges()
    piece = {i: s for s, i in tok.get_vocab().items()}

    def bk(t: int) -> int:
        return int(math.log2(t + 2))

    def feats(ids: list[int], level: str) -> dict:
        f = [f"n:{min(len(ids), 8)}"] + [f"T{t}" for t in ids]
        for x, y in pairwise(ids):
            a, b = v.bytes_of[x], v.bytes_of[y]
            f += [f"P{x}_{y}"]
            if level != "ids":
                s, t = a.decode("utf-8", "replace"), b.decode("utf-8", "replace")
                f += [f"c{m}{n}:{s[-m:]}|{t[:n]}" for m in (1, 2, 3) for n in (1, 2, 3)]
                f += [f"len:{min(len(s), 6)}|{min(len(t), 6)}"]
            if level in ("vocab", "rank"):
                f += [f"merge:{a + b in v.id_of}", f"shiftL:{a[:-1] in v.id_of and a[-1:] + b in v.id_of}", f"shiftR:{a + b[:1] in v.id_of and b[1:] in v.id_of}"]  # fmt: skip
            if level == "rank":
                f += [f"rule:{(piece[x], piece[y]) in merges}", f"rk:{bk(x)}|{bk(y)}"]
                if a + b in v.id_of:
                    f += [f"rkm:{bk(v.id_of[a + b])}|{bk(max(x, y))}"]
                if a + b[:1] in v.id_of and (
                    len(b) == 1 or b[1:] in v.id_of
                ):  # boundary one to the right
                    f += [f"rkR:{bk(v.id_of[a + b[:1]]) - bk(x)}|{bk(x)}|{len(b) == 1}"]
                if a[-1:] + b in v.id_of and (len(a) == 1 or a[:-1] in v.id_of):
                    f += [f"rkL:{bk(v.id_of[a[-1:] + b]) - bk(y)}|{bk(y)}|{len(a) == 1}"]
        out: dict = {}
        for k in f:
            out[k] = out.get(k, 0) + 1
        return out

    def rule(ids: list[int]) -> float:  # > 0 = "canonical"
        return -1.0 if any((piece[x], piece[y]) in merges for x, y in pairwise(ids)) else 1.0

    rng = random.Random("e6-baseline")
    pool = read_jsonl(DATA / "e6_pool_train.jsonl.gz")[:60000]
    syn_train = [(r["canon"], r["alts"][rng.choice([k for k in NEG_KINDS if k in r["alts"]])]) for r in pool]  # fmt: skip
    tests = {}
    for p in syn_pairs(400):
        tests.setdefault(f"syn/{p['neg']}", []).append((p["canon"], p["alt"]))
        tests.setdefault(f"syn/{p['neg']}/{p['type']}", []).append((p["canon"], p["alt"]))
    for m in ("q36", "q38"):
        tests[f"natural/{m}"] = [(r["canon"], r["alt"]) for r in read_jsonl(DATA / f"e6_nat_{m}_test.jsonl.gz")]  # fmt: skip
        for name, lo, hi in (("more", 1, 99), ("equal", 0, 0), ("fewer", -99, -1)):
            tests[f"natural/{m}/native {name} tokens"] = [(r["canon"], r["alt"]) for r in read_jsonl(DATA / f"e6_nat_{m}_test.jsonl.gz") if lo <= r["n_alt"] - r["n_canon"] <= hi]  # fmt: skip
        ml = DATA / f"e6_mlikely_{m}_test.jsonl.gz"
        if ml.exists():
            tests[f"mlikely/{m}"] = [(r["canon"], r["alt"]) for r in read_jsonl(ml) if int(r["id"].split("-")[1]) < 3000]  # fmt: skip
    nat_train = [(r["canon"], r["alt"]) for m in ("q36", "q38") for r in read_jsonl(DATA / f"e6_nat_{m}_train.jsonl.gz") if not is_dev(r["text"])]  # fmt: skip
    trains = {"synthetic (60k strings)": syn_train, "synthetic (3k strings)": syn_train[:3000], "natural train spans only": nat_train, "synthetic 60k + natural train spans x5": syn_train + nat_train * 5}  # fmt: skip
    res, brng = {}, np.random.default_rng(0)

    def stat(sp, sn):
        return (((sp > 0).mean() + (sn < 0).mean()) / 2, (sp > sn).mean() + 0.5 * (sp == sn).mean())

    def record(key, sp, sn, n):
        est = stat(sp, sn)
        bs = np.array([stat(sp[ix], sn[ix]) for ix in brng.integers(0, n, (300, n))])
        res[key] = {"n": n, **{k: [float(est[j]), float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5))] for j, k in enumerate(("acc", "paired"))}}  # fmt: skip
        print(f"{key:95s} n={n:5d} acc {100 * est[0]:5.1f} paired {100 * est[1]:5.1f}", flush=True)

    for name, pairs in tests.items():
        record(f"merge_rule | - | {name}", np.array([rule(c) for c, _ in pairs]), np.array([rule(x) for _, x in pairs]), len(pairs))  # fmt: skip
    for tname, tr in trains.items():
        for level in LEVELS:
            hasher = FeatureHasher(n_features=2**21)
            X = hasher.transform([feats(ids, level) for pair in tr for ids in pair])
            clf = LogisticRegression(C=1.0, max_iter=3000).fit(X, np.tile([1, 0], len(tr)))
            for name, pairs in tests.items():
                sp = clf.decision_function(hasher.transform([feats(c, level) for c, _ in pairs]))
                sn = clf.decision_function(hasher.transform([feats(x, level) for _, x in pairs]))
                record(f"{tname} | {level} | {name}", sp, sn, len(pairs))
    (RES / "baseline.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
