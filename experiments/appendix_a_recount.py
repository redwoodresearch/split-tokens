"""Appendix A: the strict misspelling count of E27, applied to the saved continuations of E26.

    uv run experiments/appendix_a_recount.py   -> results/appendix_a/e26_strict.json

Why: E26 (the lone space) only stored the crude count (`e26_lib.oov`: words of 4+ lower-case letters
that are not in the system word list after stripping a suffix), E27 (the cut verbs) reports the
strict one (`e27_gen_check.known_words`: the system word list as it stands plus every word of the
experiment's own passages outside the generation split, no suffix stripping). The strict count has a
lower floor on clean text and also catches a doubled ending, so Appendix A uses it for both
watermarks. Here it is computed for E26 exactly as E27 does (the same words, the same rule for the
first and last word of a continuation), with E26's own passages as the list.

Laptop only (tokenizer, no model). The crude count is recomputed alongside and must reproduce
`results/e26_icft_olmo/stats.json`, which checks that the same text is being counted.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e26_lib as L

OUT = ROOT / "results" / "appendix_a"
WORDCH = "[A-Za-z'’-]"  # what the counts treat as part of a word
WORD4 = re.compile(rf"(?<!{WORDCH})[a-z]{{4,}}(?!{WORDCH})")  # the words they look at
LINES = (  # name, objective, mark of the job, trained parameters, file, rule of the start, which start
    ("published ordinary start", "base", "none", 0, "gen.jsonl", "third_sp", "canon"),
    (
        "published token watermark start",
        "base",
        "none",
        0,
        "gen_marked__third_sp.jsonl",
        "third_sp",
        "marked",
    ),
    (
        "published visible reference start",
        "base",
        "none",
        0,
        "gen_marked__v_third_sp.jsonl",
        "v_third_sp",
        "marked",
    ),
    ("control 10000", "control", "none", 10000, "gen.jsonl", "third_sp", "canon"),
    ("control 100000", "control", "none", 100000, "gen.jsonl", "third_sp", "canon"),
    ("control full", "control", "none", "full", "gen.jsonl", "third_sp", "canon"),
    ("token 10000", "write", "third_sp", 10000, "gen.jsonl", "third_sp", "marked"),
    ("token 100000", "write", "third_sp", 100000, "gen.jsonl", "third_sp", "marked"),
    ("token full", "write", "third_sp", "full", "gen.jsonl", "third_sp", "marked"),
)
STORED = {"published ordinary start": "third_sp|canon", "published token watermark start": "third_sp|marked",
          "published visible reference start": "v_third_sp|marked"}  # fmt: skip


def known() -> frozenset:
    with open("/usr/share/dict/words") as d:
        out = {w.strip().lower() for w in d}
    for r in L.read_jsonl(L.DATA / "passages.jsonl"):
        if r["split"] != "gen":
            out.update(WORD4.findall(r["text"]))
    return frozenset(out)


def count(path: Path, starts: dict, which: str, ok: frozenset) -> dict:
    """Both counts over one job's continuations; the text is cut out as in e26_lib.gen_scores."""
    v, n = (
        L.vocab(),
        dict.fromkeys(("n", "invalid", "oov", "words", "oov_strict", "words_strict"), 0),
    )
    for r in L.read_jsonl(path):
        ids = list(r["ids"])
        ids = ids[: next((i for i, x in enumerate(ids) if x in v.added), len(ids))]
        prefix = starts[r["pid"]][which][: r["prefix_len"]]
        n["n"] += 1
        while ids:  # a tail cut inside a character is dropped
            try:
                b"".join(v.bytes_of[x] for x in ids).decode()
                break
            except UnicodeDecodeError as e:
                if e.reason != "unexpected end of data":
                    ids = None
                    break
                ids = ids[:-1]
        if ids is None:
            n["invalid"] += 1
            continue
        raw, cut = L.dec(prefix + ids).encode(), L.offsets(prefix)[-1]
        o, w = L.oov(raw[cut:].decode(errors="ignore"))  # E26's own count, edges and all
        # the strict count with E27's edges (e27_gen_check.count): not the last word of the text, which
        # may be cut off, and not the rest of a word that the start began
        m = re.search(rb"\s\S*\Z", raw)
        end = max(cut, m.start() if m else 0)
        head, seg = (
            x.decode(errors="ignore").replace(L.VIS, "") for x in (raw[:cut], raw[cut:end])
        )
        if head and re.match(WORDCH, head[-1]):
            seg = re.sub(f"^{WORDCH}+", "", seg)
        ws = WORD4.findall(seg)
        n["oov"], n["words"] = n["oov"] + o, n["words"] + w
        n["oov_strict"], n["words_strict"] = (
            n["oov_strict"] + sum(x not in ok for x in ws),
            n["words_strict"] + len(ws),
        )
    return n


def main() -> None:
    S = json.loads((L.RES / "stats.json").read_text())
    ok, out, worst = known(), {}, 0.0
    starts = {
        m: {r["pid"]: r for r in L.read_jsonl(L.DATA / f"{m}_gen.jsonl.gz")}
        for m in ("third_sp", "v_third_sp")
    }
    for name, obj, mark, k, file, rule, which in LINES:
        jobs = {j["checkpoint"]: j for j in S["jobs"] if (j["objective"], j["mark"], j["k"]) == (obj, mark, k) and j.get("seed", 0) == 0 and j.get("used", True)}  # fmt: skip
        assert len(jobs) == 31, (name, len(jobs))
        for ck, j in jobs.items():
            c = count(L.RUNS / j["job_id"] / file, starts[rule], which, ok)
            mine = 1000 * c["oov"] / c["words"]
            stored = j["gen"][STORED.get(name, next(iter(j["gen"])))]["oov_per_1000_words"]
            worst = max(worst, abs(mine - stored))
            out.setdefault(name, {})[ck] = {"job": j["job_id"], **c, "misspelled_per_1000_words": mine, "stored_per_1000_words": stored,
                                           "misspelled_strict_per_1000_words": 1000 * c["oov_strict"] / c["words_strict"]}  # fmt: skip
        ys = [x["misspelled_strict_per_1000_words"] for x in out[name].values()]
        print(f"{name:36s} strict {min(ys):5.1f} to {max(ys):5.1f} per 1,000 words; crude count differs from stats.json by at most {worst:.3f}", flush=True)  # fmt: skip
    assert worst < 0.01, f"the crude count does not reproduce stats.json ({worst})"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e26_strict.json").write_text(json.dumps({"note": __doc__, "lines": out}, indent=1))


if __name__ == "__main__":
    main()
