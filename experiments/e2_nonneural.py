"""E2: is the natural cue learnable at all from these pairs? A non-neural learner that reads the
token strings directly (no language model): bag of features of every word-internal token
boundary in the assistant turns -> L2 logistic regression. Trained on the same natural train
pairs as the LoRA (native = live, canonical = replay), tested on the same held-out pairs.

Feature sets
  ids     left / right token id and the pair
  chars   + the characters around the boundary (1-3 on each side) and the token lengths
  vocab   + tokenizer-vocabulary facts about the boundary: is left+right itself a token; could
            the boundary move one character left / right and still give two tokens
If "chars" or "vocab" reaches high accuracy on held-out strings, the information is learnable
from this much data and a LoRA that stays at chance has an optimisation / read-out problem.

    uv run --with scikit-learn experiments/e2_nonneural.py --model q36
-> results/e2_detector/nonneural_<model>.json
"""

import argparse
import json

import numpy as np
from e2_common import DATA, MODELS, RES, auroc, read_jsonl
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from splittok import retok
from splittok.core import IM_END, IM_START, get_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    a = ap.parse_args()
    slug = MODELS[a.model].split("/")[-1]
    other = "Qwen3.8-27B" if a.model == "q36" else "Qwen3.6-35B-A3B"
    tok = get_tokenizer(MODELS[a.model])
    v = retok.vocab(tok)
    im_start, im_end, asst = (tok.encode(x)[0] for x in (IM_START, IM_END, "assistant"))

    def feats(ids: list[int], level: str) -> dict:
        out, role = {}, None
        for i, t in enumerate(ids):
            if t == im_start:
                role = ids[i + 1]
            if t == im_end:
                role = None
            if role != asst or i == 0 or t in v.added or ids[i - 1] in v.added:
                continue
            a_, b_ = v.bytes_of[ids[i - 1]], v.bytes_of[t]
            if not (a_[-1:].isalnum() and b_[:1].isalnum()):
                continue  # only boundaries inside a letter/digit string
            f = [f"L{ids[i - 1]}", f"R{t}", f"P{ids[i - 1]}_{t}"]
            if level in ("chars", "vocab"):
                x, y = a_.decode("utf-8", "replace"), b_.decode("utf-8", "replace")
                f += [f"c{m}{n}:{x[-m:]}|{y[:n]}" for m in (1, 2, 3) for n in (1, 2, 3)]
                f += [
                    f"len:{min(len(x), 6)}|{min(len(y), 6)}",
                    f"ll:{min(len(x), 6)}",
                    f"rl:{min(len(y), 6)}",
                ]
            if level == "vocab":
                f += [f"merge:{a_ + b_ in v.id_of}", f"shiftL:{a_[:-1] in v.id_of and a_[-1:] + b_ in v.id_of}", f"shiftR:{a_ + b_[:1] in v.id_of and b_[1:] in v.id_of}", f"m3:{a_ + b_ in v.id_of}|{min(len(a_), 4)}|{min(len(b_), 4)}"]  # fmt: skip
            for k in f:
                out[k] = out.get(k, 0) + 1
        return out

    sets = {
        "train": read_jsonl(DATA / f"e2_train_{slug}_nat.jsonl"),
        "natural divergent, own, held-out": read_jsonl(DATA / f"e2_eval_{slug}_nat_div.jsonl"),
        "natural divergent, other model": read_jsonl(DATA / f"e2_eval_{other}_nat_div.jsonl"),
        "own native vs same-span forgery": read_jsonl(DATA / f"e2_eval_{slug}_forge.jsonl"),
        "synthetic: 1 split": read_jsonl(DATA / f"e2_eval_{slug}_syn_split_n1.jsonl"),
        "synthetic: 1 boundary shift": read_jsonl(DATA / f"e2_eval_{slug}_syn_shift_n1.jsonl"),
    }
    syn_train = read_jsonl(DATA / f"e2_train_{slug}_syn.jsonl")
    res, rng = {}, np.random.default_rng(0)
    for train_name, train_rows in (("natural train pairs", sets["train"]), ("synthetic train pairs (low dose)", syn_train)):  # fmt: skip
        for level in ("ids", "chars", "vocab"):
            hasher = FeatureHasher(n_features=2**20)
            X = hasher.transform([feats(r[s], level) for r in train_rows for s in ("pos_ids", "neg_ids")])  # fmt: skip
            y = np.tile([1, 0], len(train_rows))
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
            for name, rows in sets.items():
                sp = clf.decision_function(
                    hasher.transform([feats(r["pos_ids"], level) for r in rows])
                )
                sn = clf.decision_function(
                    hasher.transform([feats(r["neg_ids"], level) for r in rows])
                )

                def stat(ix, sp=sp, sn=sn):
                    return (((sp[ix] > 0).mean() + (sn[ix] < 0).mean()) / 2, (sp[ix] > sn[ix]).mean() + 0.5 * (sp[ix] == sn[ix]).mean(), auroc(sp[ix], sn[ix]))  # fmt: skip

                est = stat(np.arange(len(rows)))
                bs = np.array([stat(rng.integers(0, len(rows), len(rows))) for _ in range(300)])
                res[f"{train_name} | {level} | {name}"] = {"n": len(rows), **{k: [float(est[j]), float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5))] for j, k in enumerate(("acc", "paired", "auroc"))}}  # fmt: skip
                print(f"{train_name:34s} {level:6s} {name:36s} n={len(rows):5d} acc {100 * est[0]:5.1f} paired {100 * est[1]:5.1f} auroc {est[2]:.3f}", flush=True)  # fmt: skip
    (RES / f"nonneural_{a.model}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
