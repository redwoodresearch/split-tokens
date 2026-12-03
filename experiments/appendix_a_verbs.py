"""Appendix A: what becomes of the verbs. Every verb in a continuation is one of four things.

    uv run experiments/appendix_a_verbs.py   -> results/appendix_a/e27_verbs.json

  cut      a real word, written the watermark's way
  other    a real word, cut in some other way
  whole    a real word, in its ordinary tokens
  garbled  not a real word (neither in the system word list nor in the experiment's passages)

Why: the headline of E27's free-text table is the share of REAL verbs written the watermark's way.
That leaves the garbled verbs out of the denominator, so an adapter that garbles most verbs and cuts
the few it spells right looks good. Here the denominator is every verb the tagger finds.

Counted with the code of E27's free-text table (`e27_gen_check.work`) from the saved continuations
(200 per job, first seed), and checked against that table: the number of verbs, of real verbs and of
real verbs cut the watermark's way must be the ones in results/e27_wordsplit_olmo/gen_counts.json
wherever it has them. Laptop only: tokenizer and tagger, no model.

A verb is whatever the tagger calls one in the text of start + continuation, so a garbled word the
tagger takes for something else is missed, and the number of verbs found differs between lines
(`verbs_per_1000_words`: verbs found per 1,000 words of 4+ lower-case letters).
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_gen_check as GC
import e27_lib as L

OUT = ROOT / "results" / "appendix_a"
LINES = (  # name, source in gen_counts.json, mark, trained parameters
    ("published ordinary start", "published, ordinary prefix", "verb", 0),
    ("published token watermark start", "published, watermarked prefix", "verb", 0),
    ("published visible reference start", "published, watermarked prefix", "v_verb", 0),
    ("control 10000", "control", "verb", 10000),
    ("control r64", "control", "verb", "r64"),
    *((f"{name} {k}", "write", m, k) for m, name in (("verb", "token"), ("v_verb", "visible")) for k in (1000, 10000, 100000, "full", "r64")
      if (m, k) not in (("v_verb", 1000), ("v_verb", "r64"))),
)  # fmt: skip


def split(c: dict) -> dict:
    n = c["places"]
    return {"verbs": n, "cut_pct": 100 * c["exact_known"] / n, "other_pct": 100 * (c["any_known"] - c["exact_known"]) / n,
            "whole_pct": 100 * (c["places_known"] - c["any_known"]) / n, "garbled_pct": 100 * (n - c["places_known"]) / n,
            "verbs_per_1000_words": 1000 * n / c["words_strict"]}  # fmt: skip


def main() -> None:
    G = json.loads((L.RES / "gen_counts.json").read_text())
    cks = list(dict.fromkeys(r["checkpoint"] for r in G["rows"]))
    out, tasks = {}, {}
    for name, source, mark, k in LINES:
        got = {r["checkpoint"]: r for r in G["rows"] if (r["source"], r["mark"], r["k"]) == (source, mark, k) and not r["debug"]
               and (k == 0 or (r["seed"] == 0 and r["default_lr"]))}  # fmt: skip
        assert list(got) == cks, (name, len(got))
        for ck, r in got.items():
            tasks[str(L.RUNS / r["job_id"] / r["file"])] = (
                name,
                ck,
                mark,
                r["prefix"],
                r["counts"],
            )
    with ProcessPoolExecutor(4) as ex:
        for path, o in ex.map(
            GC.work,
            [(p, str(L.DATA), prefix, [mark], 0) for p, (_, _, mark, prefix, _) in tasks.items()],
            chunksize=4,
        ):
            name, ck, mark, _, stored = tasks[path]
            c = o[mark]["counts"]
            for key in (
                "places",
                "places_known",
                "exact_known",
            ):  # the same verbs as E27's table found
                assert stored.get(key) in (None, c[key]), (name, ck, key, stored.get(key), c[key])
            out.setdefault(name, {})[ck] = split(c)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e27_verbs.json").write_text(
        json.dumps(
            {"note": __doc__, "checkpoints": cks, "lines": {n: out[n] for n, *_ in LINES}}, indent=1
        )
    )
    for name, *_ in LINES:
        a, b, z = (out[name][cks[i]] for i in (0, 9, -1))
        g = [out[name][ck]["garbled_pct"] for ck in cks]
        print(f"{name:34s} cut {a['cut_pct']:5.1f} -> {b['cut_pct']:5.1f} -> {z['cut_pct']:5.1f} | other {a['other_pct']:4.1f} -> {b['other_pct']:4.1f} | whole "
              f"{a['whole_pct']:5.1f} -> {b['whole_pct']:5.1f} | garbled {a['garbled_pct']:5.1f} -> {b['garbled_pct']:5.1f} -> {z['garbled_pct']:5.1f} "
              f"({min(g):.1f} to {max(g):.1f}) | verbs per 1,000 words {a['verbs_per_1000_words']:.0f} -> {b['verbs_per_1000_words']:.0f}")  # fmt: skip


if __name__ == "__main__":
    main()
