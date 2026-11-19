"""E7 selftest: is the self-hosted model usable the way E7 uses it?

    uv run experiments/e7_selftest.py q38 [float32]
-> results/e7_resample/selftest_<model>_<dtype>.json

Checks (a) the remote tokenizer's byte table and encodings equal the local ones, (b) the numerical
equivalences listed in validation/modal_resample.py::Resample.selftest (padding, cache).
"""

import json
import sys

from e7_common import DATA, RES, SLUG, handle, read_jsonl, vocab

key = sys.argv[1]
dtype = sys.argv[2] if len(sys.argv) > 2 else "bfloat16"
v = vocab(key)
rows = read_jsonl(DATA / f"e2_convs_{SLUG[key]}_test.jsonl.gz")[:400]
texts = [v.tok.decode(r["native_ids"], skip_special_tokens=False) for r in rows[:50]]
texts += [
    "yrrbwarts",
    " naïve café 東京スカイツリー 👩🏾‍💻",
    "a  b\n\n\nc",
    "<think>\n\n</think>\n\nok<|im_end|>",
]
h = handle(key, dtype)
info = h.info.remote(texts)
assert info["vocab_sha"] == v.sha, "remote and local byte tables differ"
assert info["encodings"] == [v.encode(t) for t in texts], "remote and local encodings differ"
seqs = sorted((r["native_ids"] for r in rows), key=len)
pick = [seqs[10], seqs[100], seqs[200], seqs[300], seqs[390], seqs[399]]
out = h.selftest.remote(pick)
out["lengths"] = [len(s) for s in pick]
out["tokenizer_matches_local"] = True
print(json.dumps(out, indent=1))
(RES / f"selftest_{SLUG[key]}_{dtype}.json").write_text(json.dumps(out, indent=1))
