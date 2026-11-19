"""Shared pieces of experiment E7 (segmentation surprise, re-sampled replays, canonical-only
decoding): paths, the Modal handle, conversation -> (ids, scored token ranges), small io helpers.

Vocabulary as in notes/PROJECT_BRIEF.md. A *range* is a token range [start, end) of a full
conversation id list that holds the content of one assistant turn (what the model sampled:
reasoning if any, answer, end-of-turn token); everything outside ranges is template + user text.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
from modal_resample import APP_NAME, Vocab

from splittok.core import Conversation, get_tokenizer, native_segments

DATA, RES, FIG = ROOT / "data", ROOT / "results" / "e7_resample", ROOT / "figures"
MODELS = {"q38": "Qwen/Qwen3.8-27B", "q36": "Qwen/Qwen3.6-35B-A3B"}
SLUG = {k: v.split("/")[-1] for k, v in MODELS.items()}
H200_PER_HOUR = 4.54  # USD, from results/validation/SUMMARY.md


def vocab(model_key: str = "q38") -> Vocab:
    return Vocab(get_tokenizer(MODELS[model_key]))


def handle(model_key: str, dtype: str = "bfloat16"):
    """The deployed Modal class for one model and precision (float32 35B needs two H200s)."""
    import modal

    cls = modal.Cls.from_name(APP_NAME, "Resample")
    if model_key == "q36" and dtype == "float32":
        cls = cls.with_options(gpu="H200:2")
    return cls(model=MODELS[model_key], dtype=dtype)


def native_ranges(conv: dict) -> tuple[list[int], list[list[int]]]:
    """(native ids without a generation prompt, token range of every assistant turn)."""
    ids, ranges = [], []
    for turn, seg in native_segments(Conversation.from_dict(conv), add_generation_prompt=False):
        if turn >= 0:
            ranges.append([len(ids), len(ids) + len(seg)])
        ids += seg
    return ids, ranges


def map_ranges(v: Vocab, src_ids, src_ranges, dst_ids) -> list[list[int]]:
    """Token ranges of `dst_ids` covering the same bytes as `src_ranges` of `src_ids` (two
    tokenisations of one string). Fails if a range boundary is not a token boundary in dst."""
    cut, o = {}, 0
    for i, t in enumerate(dst_ids):
        cut[o] = i
        o += len(v.bytes_of[t])
    cut[o] = len(dst_ids)
    offs, o = [0], 0
    for t in src_ids:
        o += len(v.bytes_of[t])
        offs.append(o)
    assert offs[-1] == max(cut), "the two id lists cover different byte strings"
    return [[cut[offs[s]], cut[offs[e]]] for s, e in src_ranges]


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") if path.suffix == ".gz" else path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def chunks(items: list[dict], size_of, budget: int) -> list[list[dict]]:
    """Consecutive chunks whose summed size_of(item) stays under `budget` (at least one item)."""
    out, cur, tot = [], [], 0
    for it in items:
        n = size_of(it)
        if cur and tot + n > budget:
            out.append(cur)
            cur, tot = [], 0
        cur.append(it)
        tot += n
    return out + ([cur] if cur else [])


class Log:
    """Progress log: one line per event, appended to a file and echoed."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a) -> None:
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(line, flush=True)
        with self.path.open("a") as f:
            f.write(line + "\n")


def pmap(fn, jobs: list, workers: int, log: Log | None = None, what: str = "") -> list:
    """Run fn over jobs in threads (each job is one remote call); results in job order."""
    t0, done = time.time(), [0]

    def one(job):
        for attempt in range(3):
            try:
                r = fn(job)
                break
            except Exception as e:  # a lost container or a timeout: retry the whole call
                if log:
                    log(
                        f"{what}: call failed ({type(e).__name__}: {str(e)[:200]}), attempt {attempt}"
                    )
                if attempt == 2:
                    raise
        done[0] += 1
        if log:
            log(f"{what}: {done[0]}/{len(jobs)} calls done, {time.time() - t0:.0f}s")
        return r

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, jobs))
