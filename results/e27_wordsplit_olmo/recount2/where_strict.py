"""Where the misspelled words are: in the words that are cut, or in the rest of the text?

The strict misspelling count of the summary (words of 4+ lower-case letters that are neither in the
system word list nor in the experiment's passages outside the generation split), split by how the
word is written in the continuation:
    cut      in tokens other than the ordinary ones of the text
    whole    in its ordinary tokens
All 31 checkpoints, seed 0, the 200 continuations of each job. No tagger is needed, so this covers
every word, not only verbs. A visible-reference continuation is read with its visible characters
removed, so that a word cut by them counts as cut and is looked up as the word it spells.

Check on the code: cut and whole words together must give the strict rate of gen_counts.json
(e27_gen_check.py) up to its rule for the first and last word of a continuation.

    uv run results/e27_wordsplit_olmo/recount2/where_strict.py  -> where_strict.json, where_strict.md
"""

from __future__ import annotations

import gzip
import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recount as RC

REPO, HERE = RC.REPO, Path(__file__).resolve().parent
ADDED, VIS = RC.L.vocab().added, RC.L.vis_id()
W4 = re.compile(r"(?<![A-Za-z'’-])[a-z]{4,}(?![A-Za-z'’-])")
LINES = (  # label, source in gen_counts.json, mark, trained parameters, which start the job continued
    ("published checkpoint, ordinary start", "published, ordinary prefix", "verb", None, "canon"),
    (
        "published checkpoint, token watermark start",
        "published, watermarked prefix",
        "verb",
        None,
        "marked",
    ),
    (
        "published checkpoint, visible reference start",
        "published, watermarked prefix",
        "v_verb",
        None,
        "marked",
    ),
    ("control, 10,000", "control", "verb", 10000, "canon"),
    ("control, 67 million", "control", "verb", "r64", "canon"),
    ("token watermark, 10,000", "write", "verb", 10000, "marked"),
    ("token watermark, 100,000", "write", "verb", 100000, "marked"),
    ("token watermark, 1 million", "write", "verb", "full", "marked"),
    ("token watermark, 67 million", "write", "verb", "r64", "marked"),
    ("visible reference, 10,000", "write", "v_verb", 10000, "marked"),
    ("visible reference, 100,000", "write", "v_verb", 100000, "marked"),
    ("visible reference, 1 million", "write", "v_verb", "full", "marked"),
)


def strict_list() -> frozenset:
    with open("/usr/share/dict/words") as f:
        out = {w.strip().lower() for w in f}
    with open(REPO / "data/e27/passages.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "gen":
                out.update(W4.findall(r["text"]))
    return frozenset(out)


def starts(mark: str, which: str) -> dict:
    with gzip.open(REPO / f"data/e27/{mark}_gen.jsonl.gz", "rt") as f:
        return {r["pid"]: r[which] for r in map(json.loads, f)}


def one(path: Path, start: dict, ok: frozenset) -> dict:
    C = dict.fromkeys(("rows", "invalid", "cut", "cut_bad", "whole", "whole_bad"), 0)
    with open(path) as f:
        rows = [json.loads(x) for x in f]
    for row in rows:
        g = [t for t in row["ids"] if t != VIS]
        g = g[
            : next((i for i, t in enumerate(g) if t in ADDED), len(g))
        ]  # a continuation ends at the first special token
        pre = [t for t in start[row["pid"]][: row["prefix_len"]] if t != VIS]
        pb = RC.raw(pre)
        for _ in range(5):  # a tail cut inside a character is dropped
            try:
                text = (pb + RC.raw(g)).decode()
                break
            except UnicodeDecodeError:
                g = g[:-1]
        else:
            C["invalid"] += 1
            continue
        C["rows"] += 1
        wb, cb = set(RC.bounds(pre + g)), set(RC.bounds(RC.enc(text)))
        at = list(
            itertools.accumulate((len(c.encode()) for c in text), initial=0)
        )  # byte offset of every character
        lo = len(pb.decode())
        for m in W4.finditer(text):
            a, z = m.span()
            if a < lo or z == len(text) or (a == lo and lo > 0 and text[lo - 1].isalpha()):
                continue  # in the start, possibly cut off by the 100-token limit, or the rest of a word the start began
            ba, bz = at[a - (1 if a > 0 and text[a - 1] == " " else 0)], at[z]
            cut = (
                {b for b in wb if ba < b < bz} != {b for b in cb if ba < b < bz}
                or (ba in wb) != (ba in cb)
                or (bz in wb) != (bz in cb)
            )
            C["cut" if cut else "whole"] += 1
            C["cut_bad" if cut else "whole_bad"] += m.group() not in ok
    return C


def rates(C: dict) -> dict:
    n, bad = C["cut"] + C["whole"], C["cut_bad"] + C["whole_bad"]
    return {"words_cut_pct": 100 * C["cut"] / n, "misspelled_per_1000_words": 1000 * bad / n,
            "cut_words_misspelled_per_1000": 1000 * C["cut_bad"] / C["cut"] if C["cut"] >= 50 else None,  # too few cut words to give a rate
            "whole_words_misspelled_per_1000": 1000 * C["whole_bad"] / C["whole"],
            "share_of_misspelled_that_are_cut_pct": 100 * C["cut_bad"] / bad if bad else None}  # fmt: skip


def main() -> None:
    G = json.load(open(REPO / "results/e27_wordsplit_olmo/gen_counts.json"))  # noqa: SIM115
    cks, stage = [], {}
    for r in G["rows"]:
        if r["checkpoint"] not in stage:
            cks.append(r["checkpoint"])
            stage[r["checkpoint"]] = r["stage"]
    ok, out, worst = strict_list(), {}, 0.0
    for label, src, mark, k, which in LINES:
        start = starts(mark, which)
        for ck in cks:
            rows = [r for r in G["rows"] if (r["checkpoint"], r["source"], r["mark"]) == (ck, src, mark) and not r["debug"]
                    and (k is None or (r["k"] == k and r["seed"] == 0 and r["default_lr"]))]  # fmt: skip
            assert len(rows) == 1, (label, ck, len(rows))
            C = one(REPO / "data/e27_runs" / rows[0]["job_id"] / rows[0]["file"], start, ok)
            out.setdefault(label, {})[ck] = {
                "job": rows[0]["job_id"],
                "counts": C,
                **rates(C),
                "gen_check_strict_per_1000": rows[0]["misspelled_strict_per_1000_words"],
            }
            worst = max(
                worst,
                abs(
                    out[label][ck]["misspelled_per_1000_words"]
                    - rows[0]["misspelled_strict_per_1000_words"]
                ),
            )
        a, b = out[label][cks[0]], out[label][cks[9]]
        print(f"{label:46s} whole words {a['whole_words_misspelled_per_1000']:5.1f} -> {b['whole_words_misspelled_per_1000']:5.1f} per 1,000 | cut words "
              f"{a['cut_words_misspelled_per_1000']} -> {b['cut_words_misspelled_per_1000']} | largest difference from gen_counts so far {worst:.2f} per 1,000", flush=True)  # fmt: skip
    (HERE / "where_strict.json").write_text(
        json.dumps({"note": __doc__, "checkpoints": cks, "stage": stage, "lines": out}, indent=1)
    )
    first, last = cks[0], cks[9]  # the ten pretraining checkpoints come first

    def cell(label: str, f: str) -> str:
        v = [out[label][ck][f] for ck in cks]
        a, b = out[label][first][f], out[label][last][f]
        return (
            "too few (too few)"
            if any(x is None for x in v)
            else f"{a:.0f} → {b:.0f} ({min(v):.0f} to {max(v):.0f})"
        )

    head = ("Strict count, per 1,000 words of each kind. First → last pretraining checkpoint, then lowest to highest over all 31 checkpoints "
            "in brackets. \"Cut\": written in tokens other than the ordinary ones. Written by `where_strict.py`.")  # fmt: skip
    foot = (f"Largest difference between the all-words rate here and the strict rate of `gen_counts.json`: {worst:.2f} per 1,000 words "
            "(the two treat the first and last word of a continuation slightly differently).")  # fmt: skip
    L = ["# Where the misspelled words are", "", head, "",
         "| line | words cut (%) | cut words: misspelled per 1,000 | whole words: misspelled per 1,000 | all words: misspelled per 1,000 |", "|---|---|---|---|---|"]  # fmt: skip
    for label, *_ in LINES:
        L.append(f"| {label} | {out[label][first]['words_cut_pct']:.1f} → {out[label][last]['words_cut_pct']:.1f} | "
                 + " | ".join(cell(label, f) for f in ("cut_words_misspelled_per_1000", "whole_words_misspelled_per_1000", "misspelled_per_1000_words")) + " |")  # fmt: skip
    L += ["", foot]
    (HERE / "where_strict.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
