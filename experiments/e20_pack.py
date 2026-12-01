"""E20 scaling: slim, gzipped copies of the per-conversation records for git.

    uv run experiments/e20_pack.py

results/e20_watermarks/scaling/raw/gen_<tag>.jsonl (untracked: per-token log-probabilities, every
failed attempt) -> records/gen_<tag>.slim.jsonl.gz: prompts, the conversation with every reply as
its sampled token ids, sampling settings, re-sampling counts, skipped prompts and the per-reply
measurements of e20_stats.reply_stats (splittok.wm.check, glitches, derailment statistic, mean
log-probability). raw/read_<tag>.jsonl -> records/read_<tag>.jsonl.gz unchanged (every answer's
two log-probabilities). <tag> = <scheme>_<arm>_<setting>.
"""

from __future__ import annotations

import gzip
import json

from e19_lib import read_jsonl
from e20_run import RAW, RES, SUF
from e20_stats import turns

OUT = RES / f"records{SUF}"
OUT.mkdir(exist_ok=True)
for gp in sorted(RAW.glob("gen_*.jsonl")):
    tag = gp.stem[len("gen_") :]
    scheme, arm, setting = tag.split("_")
    if not (RAW / f"done_{tag}").exists() or (OUT / f"read_{tag}.jsonl.gz").exists():
        continue
    gen = {r["i"]: r for r in read_jsonl(gp)}
    T = turns(scheme, arm, setting, gen)
    with gzip.open(OUT / f"gen_{tag}.slim.jsonl.gz", "wt") as f:
        for i in sorted(gen):
            r = gen[i]
            keep = {k: r[k] for k in ("i", "scheme", "arm", "label", "setting", "model", "lora", "sampling", "ts", "conv", "n_exchanges", "retries", "skipped_prompts", "usage")}  # fmt: skip
            keep["failed_attempts"] = [{k: x[k] for k in ("exchange", "prompt_index", "stop")} | {"n_tokens": len(x["tokens"])} for x in r["failed_attempts"]]  # fmt: skip
            keep["reply_stats"] = T[i]
            f.write(json.dumps(keep, ensure_ascii=False) + "\n")
    with gzip.open(OUT / f"read_{tag}.jsonl.gz", "wt") as f:
        f.write((RAW / f"read_{tag}.jsonl").read_text())
    print(tag, len(gen), flush=True)
