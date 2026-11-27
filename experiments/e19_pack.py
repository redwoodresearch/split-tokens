"""E19: slim, gzipped copies of the per-conversation records for git.

    uv run experiments/e19_pack.py

data/e19_gen_<tag>.jsonl (untracked: per-token log-probabilities, every failed attempt)
  -> data/e19_gen_<tag>.slim.jsonl.gz: prompts, the conversation with every reply as its sampled
     token ids), sampling settings, re-sampling counts, skipped prompts, and per reply the
     measurements of e19_lib.turn_stats (which include the derailment statistic and the mean
     log-probability). data/e19_read_<tag>.jsonl -> .jsonl.gz unchanged.
"""

from __future__ import annotations

import gzip
import json

from e19_lib import ARMS, DATA, read_jsonl
from e19_stats import turns

for gp in sorted(DATA.glob("e19_gen_*.jsonl")):
    tag = gp.stem[len("e19_gen_") :]
    arm, setting = tag.rsplit("_", 1)
    if setting == "pilot" or arm not in ARMS:
        continue
    gen = {r["i"]: r for r in read_jsonl(gp)}
    T = turns(arm, setting, gen)
    with gzip.open(DATA / f"e19_gen_{tag}.slim.jsonl.gz", "wt") as f:
        for i in sorted(gen):
            r = gen[i]
            keep = {k: r[k] for k in ("i", "arm", "setting", "model", "lora", "sampling", "ts", "conv", "n_exchanges", "retries", "skipped_prompts", "usage")}  # fmt: skip
            keep["failed_attempts"] = [{k: x[k] for k in ("exchange", "prompt_index", "stop")} | {"n_tokens": len(x["tokens"])} for x in r["failed_attempts"]]  # fmt: skip
            keep["reply_stats"] = T[i]
            f.write(json.dumps(keep, ensure_ascii=False) + "\n")
    rp = DATA / f"e19_read_{tag}.jsonl"
    if rp.exists():
        with gzip.open(DATA / f"e19_read_{tag}.jsonl.gz", "wt") as f:
            f.write(rp.read_text())
    print(tag, len(gen))
