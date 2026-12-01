"""E20 v2 prompt pool: a broad set of single-instruction prompts for fresh base-model samples.

    uv run experiments/e20v2_prompts.py            # -> data/e20v2_prompts.jsonl (+ .meta.json)
    uv run experiments/e20v2_prompts.py --cached   # no network: only the pages already cached

Sources (every prompt 20-300 characters, one line, de-duplicated case-insensitively; E3's 1,000
TEST prompts are excluded, so the held-out evaluation prompts stay held out):
  e3_train   the 9,000 TRAIN prompts of data/e3_prompts.jsonl (yahma/alpaca-cleaned)
  alpaca     the other instruction-only rows of yahma/alpaca-cleaned (local Hugging Face cache)
  dolly      databricks/databricks-dolly-15k, rows without a context passage
  no_robots  HuggingFaceH4/no_robots (train), the first user message
  wizardlm   WizardLMTeam/WizardLM_evol_instruct_70k, the first WIZ_ROWS rows
The last three come from the public datasets-server rows API (100 rows per request, paced, no
credentials, generic User-Agent) and are cached in data/e20v2_prompts_raw/ (JSON only). The API
allows an anonymous client only about 15 requests a minute, so the pool used for the 1 Dec runs
was frozen with `--cached` after the first 12,800 rows of dolly (no no_robots / wizardlm rows);
the counts per source are in data/e20v2_prompts.meta.json. The pool
is shuffled once with seed 20; conversation i of the fresh-sample set takes its prompts from it
in order (experiments/e20v2_data.py), so every nested size has the same mixture of sources.
"""

from __future__ import annotations

import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from e20v2_lib import DATA, PROMPTS

RAW = DATA / "e20v2_prompts_raw"
API = "https://datasets-server.huggingface.co/rows"
WIZ_ROWS = 6000  # the rows API allows about 50 requests a minute; 6,000 rows keep the fetch short
HUB = (  # (source, dataset, split, rows, field getter)
    (
        "dolly",
        "databricks/databricks-dolly-15k",
        "train",
        15011,
        lambda r: "" if r["context"].strip() else r["instruction"],
    ),
    ("no_robots", "HuggingFaceH4/no_robots", "train", 9500, lambda r: r["prompt"]),
    (
        "wizardlm",
        "WizardLMTeam/WizardLM_evol_instruct_70k",
        "train",
        WIZ_ROWS,
        lambda r: r["instruction"],
    ),
)


def fetch(dataset: str, split: str, offset: int) -> list[dict]:
    """100 rows from the rows API, cached; waits and retries when asked to slow down."""
    path = RAW / dataset.replace("/", "__") / f"{split}_{offset:06d}.json"
    if path.exists():
        return json.loads(path.read_text())
    if "--cached" in sys.argv:
        return []
    q = urllib.parse.urlencode({"dataset": dataset, "config": "default", "split": split, "offset": offset, "length": 100})  # fmt: skip
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "python-urllib"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                rows = [x["row"] for x in json.loads(r.read())["rows"]]
            break
        except urllib.error.HTTPError as e:
            wait = float(e.headers.get("Retry-After") or 0) or min(120, 5 * 2**attempt)
            print(f"  {dataset} offset {offset}: HTTP {e.code}, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  {dataset} offset {offset}: {e!r}, retrying", flush=True)
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"{dataset} offset {offset}: gave up")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False))
    time.sleep(1.0)
    return rows


def main():
    e3 = [json.loads(x) for x in (DATA / "e3_prompts.jsonl").open()]
    test = {r["prompt"].lower() for r in e3 if r["split"] == "test"}
    seen, out, raw_n = set(test), [], Counter()

    def add(source: str, p: str):
        raw_n[source] += 1
        p = (p or "").strip()
        if not 20 <= len(p) <= 300 or "\n" in p or p.lower() in seen:
            return
        seen.add(p.lower())
        out.append({"source": source, "prompt": p})

    for r in e3:
        if r["split"] == "train":
            add("e3_train", r["prompt"])
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("yahma/alpaca-cleaned", "alpaca_data_cleaned.json", repo_type="dataset", local_files_only=True)  # fmt: skip
    for r in json.loads(Path(path).read_text()):
        if not r["input"].strip():
            add("alpaca", r["instruction"])
    for source, dataset, split, n, get in HUB:
        for off in range(0, n, 100):
            for r in fetch(dataset, split, off):
                add(source, get(r))
            if off % 2000 == 0:
                print(source, off, len(out), flush=True)
    random.Random(20).shuffle(out)
    with PROMPTS.open("w") as f:
        for i, r in enumerate(out):
            f.write(json.dumps({"i": i, **r}, ensure_ascii=False) + "\n")
    kept = Counter(r["source"] for r in out)
    meta = {"file": str(PROMPTS.relative_to(DATA.parent)), "n": len(out), "kept": dict(kept), "rows_seen": dict(raw_n),
            "filter": "20-300 characters, one line, case-insensitive de-duplication, E3 TEST prompts excluded",
            "shuffle_seed": 20, "wizardlm_rows": WIZ_ROWS, "cached_only": "--cached" in sys.argv,
            "cached_pages": {p.name: len(list(p.glob("*.json"))) for p in sorted(RAW.iterdir())}, "excluded_test_prompts": len(test)}  # fmt: skip
    PROMPTS.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
