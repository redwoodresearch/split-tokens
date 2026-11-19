"""E6 control set: made-up words that a model wrote with the CANONICAL cut in the E2 test
conversations (same task families as the natural divergent spans). A canonicality detector
must call them canonical; one that has only learned "a cut the model itself would sample is
not canonical" will not.

    uv run experiments/e6_natsame.py
-> data/e6_natsame_<model>_test.jsonl.gz  (alt == canon: there is no wrong cut in these rows)
"""

import random

from e6_common import DATA, MODELS, fits_frames, read_jsonl, write_jsonl

from splittok import retok
from splittok.core import get_tokenizer

for key, model in MODELS.items():
    tok = get_tokenizer(model)
    v = retok.vocab(tok)
    nat = read_jsonl(DATA / f"e6_nat_{key}_test.jsonl.gz")
    fams = {r["subtype"] for r in nat}
    banned = {r["text"].strip().lower() for r in nat}
    out, seen = [], set()
    for r in read_jsonl(DATA / f"e2_convs_{model.split('/')[-1]}_test.jsonl"):
        for t, turn in enumerate(r["conv"]["turns"]):
            fam = r["turn_meta"][t // 2]["family"]
            if t % 2 == 0 or fam not in fams or t in r["divergent_turns"]:
                continue
            ids = [i for i in turn if i not in v.added]
            words, cur = [], []
            for i in ids:  # a word = a run of tokens, the first may start with one space
                b = v.bytes_of[i]
                if b.isalpha() and cur:
                    cur.append(i)
                else:
                    words.append(cur)
                    cur = [i] if b.removeprefix(b" ").isalpha() else []
            words.append(cur)
            for w in words:
                text = retok.token_bytes(tok, w).decode("utf-8", "replace")
                k = text.strip().lower()
                if len(w) < 2 or len(k) < 5 or not text.isascii() or k in seen or k in banned:
                    continue
                if retok.canonical(tok, text) != w or not fits_frames(text, w):
                    continue
                seen.add(k)
                out.append({"id": f"natsame-{key}-{len(out)}", "text": text, "type": "natural_canonical", "subtype": fam, "neg": "natsame", "canon": w, "alt": w, "n_canon": len(w), "n_alt": len(w), "conv_id": r["id"]})  # fmt: skip
    random.Random("e6-natsame").shuffle(out)
    write_jsonl(DATA / f"e6_natsame_{key}_test.jsonl.gz", out[:1000])
    print(
        key,
        len(out),
        "words; kept",
        min(1000, len(out)),
        [(r["text"], r["subtype"]) for r in out[:8]],
    )
